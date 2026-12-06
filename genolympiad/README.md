# GenOlympiad Evaluator

The official judging of [GenOlympiad](https://github.com/GenOlympiad/GenOlympiad): 801 hard text-to-image prompts over nine capability axes. Each task program asks a judge VLM (Gemini 2.5 Flash) easy and hard questions about the image and scores the answers with code.

## What this package does

- `GenOlympiadEvaluator(results_dir, judge_model, workers)` judges folders of `<task_id>.png` with the official harness, in-process: `evaluate(image_dir, run_name, not_generated)` runs the same steps as upstream `eval.py --images` (import the images, judge every task, aggregate, write the report) and returns its summary: strict / relaxed overall and per axis, scored / withheld / not-generated counts and the withheld rate.
- `compute_batch_scores(images_np, prompts, not_generated)` judges one batch and returns per-image `METRICS` (NaN = no score); their NaN-skipping means are upstream's overall / per-axis strict and relaxed and the withheld rate (%). Checked: batches of 8 over the 45 Sana images give the same per-task results and averages as the official run, with no new judge calls.
- `fetch_upstream()` downloads the harness (engine + 801 task programs) at commit `34c18e8` once, to `~/.cache/genolympiad_evaluator` (or `$GENOLYMPIAD_CACHE`), and checks its task tree hash. The harness checks every task file against that tree before judging.

## What changed from the original GenOlympiad

- Nothing in the harness: it is imported from the pinned commit and called unmodified. Only `eval.py`'s command line is replaced by the class.
- The evaluator makes one tiny call to the judge model first, because upstream stops only on a refused key. Any other failure (for example a 404 for a model the key cannot use) is retried and then silently marks every task as withheld.
- Prompts are not part of this package: they are the `diffusion-bench/genolympiad` eval set (same commit, same sha256s).
- Checked on 45 released Sana 1.6B images (5 per axis, Gemini 3.5 Flash judge): replaying the official run's judge cache (4673 answers) with this evaluator on Python 3.13, numpy 2.2 and scipy 1.15 makes no new judge calls, writes byte-for-byte the same 45 per-task score files, and gives the same overall and per-axis scores.

## Installation

```bash
uv pip install "git+https://github.com/End2End-Diffusion/diffusionbench-evals.git#subdirectory=genolympiad"
```

`rapidocr-onnxruntime==1.4.4` (upstream's OCR pin) declares `python<3.13` but runs on 3.13. On Python 3.13, add to the consuming project's `pyproject.toml`:

```toml
[[tool.uv.dependency-metadata]]
name = "rapidocr-onnxruntime"
version = "1.4.4"
requires-python = ">=3.6"
requires-dist = ["pyclipper>=1.2.0", "opencv-python>=4.5.1.48", "numpy<3.0.0,>=1.19.5", "six>=1.15.0", "Shapely!=2.0.4,>=1.7.1", "PyYAML", "Pillow", "onnxruntime>=1.7.0", "tqdm"]
```

## Quick start

```python
from genolympiad_evaluator import GenOlympiadEvaluator   # needs GEMINI_API_KEY; judge: $GENOLYMPIAD_JUDGE_MODEL (default gemini-2.5-flash)

ev = GenOlympiadEvaluator("results/genolympiad", workers=16)
r = ev.evaluate("images/", "my-model-step50000",
                not_generated="images/not_generated.txt")   # prompts the text encoder would truncate
print(r["strict"], r["relaxed"], r["withheld_rate"])
```

## Reading the scores

- **Withheld tasks are not zeros.** When the judge cannot ground the evidence (text it cannot read, objects it cannot box), the task is withheld and left out of the mean. Report the withheld rate (in %) with the score.
- Strict is the share of scored tasks that pass every hard question; relaxed is the mean weighted share of hard questions passed.
- Upstream never cuts a prompt. Tasks listed in `not_generated` are reported as not generated.

## Reproducibility

- Judge calls use temperature 0 and a fixed model id. Gemini is still not bit-deterministic, so fresh judging of the same images can differ slightly.
- Answers are cached in `<results_dir>/.cache`, keyed by model, image and question. Withheld tasks are re-read up to four times with keys that include `run_name`. Keep the cache with the results: re-judging the same images with the same `run_name` and cache replays the same scores with no API calls.
- Per-task score files record `image_sha256` and `prompt_sha256`.

## Citation

```bibtex
@misc{hu2026genolympiadbenchmarkingfrontierimage,
  title={GenOlympiad: Benchmarking Frontier Image Models at Their Capability Boundaries},
  author={Xi Hu and Martin Bell and Liang Zheng},
  year={2026},
  eprint={2610.26850},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2610.26850}
}
```

Upstream code: MIT. Task files: CC BY 4.0.
