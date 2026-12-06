"""GenOlympiad evaluator: the official harness (engine + 801 task programs), fetched at a pinned commit
and called in-process exactly as its ``eval.py --images`` does, for a folder or batch by batch."""

import fcntl
import importlib.util
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

UPSTREAM_REPO = "GenOlympiad/GenOlympiad"
UPSTREAM_COMMIT = "34c18e8d01ca612a0d5eff8deabb1c45b8c21ae4"
TREE_SHA256 = "15e9316821a75b658450d59137e83fe8eab0874215b86dd45e1b276be38e1fb4"  # data/tasks.json at the commit
JUDGE_MODEL = os.environ.get("GENOLYMPIAD_JUDGE_MODEL", "gemini-2.5-flash")  # default: the leaderboard judge


def fetch_upstream(cache_dir: Optional[str] = None) -> Path:
    """Download the harness at UPSTREAM_COMMIT once and return its folder (checks the task tree hash)."""
    root = Path(cache_dir or os.environ.get("GENOLYMPIAD_CACHE", "~/.cache/genolympiad_evaluator")).expanduser()
    dest = root / UPSTREAM_COMMIT
    if not dest.exists():
        root.mkdir(parents=True, exist_ok=True)
        with open(root / f"{UPSTREAM_COMMIT}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # one download per cache dir; other processes wait, then reuse it
            if not dest.exists():
                url = f"https://codeload.github.com/{UPSTREAM_REPO}/tar.gz/{UPSTREAM_COMMIT}"
                with urllib.request.urlopen(url, timeout=300) as r:
                    data = r.read()
                tmp = Path(tempfile.mkdtemp(dir=root))
                try:
                    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                        tar.extractall(tmp, filter="data")
                    (top,) = tmp.iterdir()  # GenOlympiad-<commit>/
                    try:
                        top.rename(dest)  # atomic: dest is complete or absent
                    except OSError:  # a process the lock cannot see (e.g. a filesystem without flock) won
                        if not dest.exists():
                            raise
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)
    tree = json.loads((dest / "data" / "tasks.json").read_text(encoding="utf-8"))["tree_sha256"]
    if tree != TREE_SHA256:
        raise RuntimeError(f"GenOlympiad task tree in {dest} is {tree}, expected {TREE_SHA256}")
    return dest


def _import_harness(upstream: Path) -> None:
    """Import upstream's ``genolympiad`` package from its folder, leaving sys.path untouched."""
    pkg = (upstream / "genolympiad").resolve()
    loaded = sys.modules.get("genolympiad")
    if loaded is not None:
        if Path(loaded.__file__).resolve().parent != pkg:
            raise ImportError(f"another 'genolympiad' is already imported from {loaded.__file__}, expected {pkg}")
        return
    spec = importlib.util.spec_from_file_location("genolympiad", pkg / "__init__.py",
                                                  submodule_search_locations=[str(pkg)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["genolympiad"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop("genolympiad", None)
        raise


class GenOlympiadEvaluator:
    """Judge images with the official GenOlympiad harness (needs ``GEMINI_API_KEY``): a folder of
    ``<task_id>.png`` with ``evaluate``, or batches of (image, prompt) with ``compute_batch_scores``.

    Judge answers are cached in ``<results_dir>/.cache`` (keyed by model, image and question; re-reads of
    withheld tasks also by ``run_name``), so re-judging the same images with the same ``run_name`` and
    cache replays the same scores without API calls.
    """

    AXES = ("text", "cfact", "symbol", "world", "phys", "quant", "spatial", "latent", "long")
    # Per image; NaN = no score. The NaN-skipping mean of each over all images gives upstream's report:
    # strict / relaxed over scored tasks, withheld = withheld rate in % of judged tasks,
    # not_generated = % of tasks whose prompt the model could not take whole.
    METRICS = ("strict", "relaxed", "withheld", "not_generated") + tuple(
        f"{a}_{m}" for a in AXES for m in ("strict", "relaxed"))

    def __init__(self, results_dir: str, judge_model: str = JUDGE_MODEL, workers: int = 16,
                 run_name: str = "batches"):
        self.results_dir = os.path.abspath(results_dir)
        self.judge_model = judge_model
        self.workers = workers
        self.run_name = run_name
        self._batches = 0
        self.key = os.environ.get("GEMINI_API_KEY")
        if not self.key:
            raise RuntimeError("Set GEMINI_API_KEY: the GenOlympiad judge is Gemini.")
        _import_harness(fetch_upstream())
        from genolympiad import images, pipeline, report, tasks
        self.images, self.pipeline, self.report, self.tasks = images, pipeline, report, tasks
        ok, problems, _ = tasks.verify()
        if not ok:
            raise RuntimeError("GenOlympiad task files do not match data/tasks.json: " + "; ".join(problems[:5]))
        self.entries = tasks.select(tasks.load_index())
        self.by_prompt = {tasks.prompt_of(e): e for e in self.entries}
        self.axis_short = tasks.axis_short()
        self.check_judge()

    def check_judge(self) -> None:
        """One tiny call to the judge model. Upstream stops only on a refused key; any other failure
        (e.g. a 404 for a model the key cannot use) is retried and then silently marks every task withheld."""
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.judge_model}:generateContent",
            data=json.dumps({"contents": [{"parts": [{"text": "Reply OK"}]}],
                             "generationConfig": {"maxOutputTokens": 8}}).encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.key})
        try:
            urllib.request.urlopen(req, timeout=60).read()
        except urllib.error.HTTPError as err:
            message = json.loads(err.read() or b"{}").get("error", {}).get("message", "")
            raise RuntimeError(f"Judge model {self.judge_model} is not usable ({err.code}): {message}") from None

    def evaluate(self, image_dir: str, run_name: str, not_generated: Optional[str] = None) -> Dict:
        """Score ``<image_dir>/<task_id>.png``; same steps as upstream ``eval.py --images``.
        ``not_generated``: file of task ids whose prompt the model could not take whole.
        Returns upstream's summary (strict/relaxed overall and per axis, counts, withheld_rate in %)
        plus ``provenance``."""
        listed = frozenset(self.images.load_id_list(not_generated)) if not_generated else frozenset()
        limits = self.images.Limits(not_generated_ids=listed)
        run_dir = os.path.join(self.results_dir, run_name)
        os.makedirs(run_dir, exist_ok=True)
        started = time.time()

        def log(message):
            print(message, flush=True)
            with open(os.path.join(run_dir, "run.log"), "a", encoding="utf-8") as fh:
                fh.write(message + "\n")

        ledger = self.images.import_folder(image_dir, self.entries, run_dir, limits=limits, log=log)
        judged = self.pipeline.judge_all(self.entries, run_dir, judge="gemini", judge_model=self.judge_model,
                                         cache_dir=os.path.join(self.results_dir, ".cache"), key=self.key,
                                         workers=self.workers, log=log)
        summary = self.report.aggregate(self.entries, self.pipeline.merge(self.entries, run_dir),
                                        axis_names=self.tasks.axis_names())
        ledger.pop("made_in_this_run", 0)
        spend = {"images_made": 0, "paid_vlm_reads": judged["paid_vlm_reads"],
                 "vlm_reads": sum(s.get("vlm_reads", 0) for s in judged["scores"].values()),
                 "usd": 0.0, "minutes": round((time.time() - started) / 60.0, 1)}
        self.report.write(run_dir, summary, generation=ledger, spend=spend)
        summary["provenance"] = {"upstream_commit": UPSTREAM_COMMIT, "judge_model": self.judge_model}
        return summary

    def compute_batch_scores(self, images_np: np.ndarray, prompts: List[str],
                             not_generated: Optional[List[bool]] = None) -> Dict[str, np.ndarray]:
        """Judge one batch of uint8 HWC images with their GenOlympiad prompts; see METRICS.
        ``not_generated[i]``: the model could not take prompt i whole (upstream never cuts prompts).
        Each task is judged independently, so batching does not change any task's score."""
        n = len(prompts)
        scores = {m: np.full(n, np.nan) for m in self.METRICS}
        skip = list(not_generated) if not_generated is not None else [False] * n
        self._batches += 1
        batch_dir = os.path.join(self.results_dir, "batches", f"{os.getpid()}-{self._batches}")
        image_dir = os.path.join(batch_dir, "images")
        os.makedirs(image_dir, exist_ok=True)
        entries = {}
        for i, (img, prompt) in enumerate(zip(images_np, prompts)):
            entry = self.by_prompt.get(prompt)
            if entry is None:
                print(f"[GenOlympiad] Warning: prompt {i} is not a GenOlympiad prompt, skipping")
                continue
            scores["not_generated"][i] = 100.0 if skip[i] else 0.0
            if not skip[i]:
                Image.fromarray(img).save(os.path.join(image_dir, entry["task_id"] + ".png"))
                entries[i] = entry
        if not entries:
            return scores

        # The run folder's name keys the re-reads of withheld tasks: keep it fixed for replayable scores.
        run_dir = os.path.join(batch_dir, self.run_name)
        batch = list(entries.values())
        self.images.import_folder(image_dir, batch, run_dir, limits=self.images.Limits(), log=lambda m: None)
        self.pipeline.judge_all(batch, run_dir, judge="gemini", judge_model=self.judge_model,
                                cache_dir=os.path.join(self.results_dir, ".cache"), key=self.key,
                                workers=self.workers, log=lambda m: None)
        merged = self.pipeline.merge(batch, run_dir)
        for i, entry in entries.items():
            r = merged[entry["task_id"]]
            if r["status"] == "scored":
                axis = self.axis_short[entry["axis"]]
                for m in ("strict", "relaxed"):
                    scores[m][i] = scores[f"{axis}_{m}"][i] = r[m]
                scores["withheld"][i] = 0.0
            else:
                scores["withheld"][i] = 100.0
        self._warn_on_failed_reads(run_dir)
        return scores

    @staticmethod
    def _warn_on_failed_reads(run_dir: str) -> None:
        """Upstream turns judge requests that fail after its retries into withheld tasks; say so."""
        failed = 0
        for root, _, files in os.walk(os.path.join(run_dir, ".work")):
            for f in files:
                if f.endswith(".log"):
                    with open(os.path.join(root, f), encoding="utf-8", errors="replace") as fh:
                        failed += sum("gave no answer" in line for line in fh)
        if failed:
            print(f"[GenOlympiad] Warning: {failed} judge request(s) failed after retries in {run_dir}; "
                  "the affected tasks count as withheld (as upstream does).")
