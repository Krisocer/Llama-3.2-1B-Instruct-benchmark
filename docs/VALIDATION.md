# Validation record

Initial functional validation date: 2026-11-30 (America/New_York).

## Checks completed

- Installed the locked CPU environment from `uv.lock`; Windows PowerShell `scripts/setup.ps1 -Device cpu` succeeded.
- Runtime: Python 3.11.15, PyTorch 2.9.1+cpu, Transformers 4.57.6, lm_eval 0.4.13, datasets 5.0.1.
- `ruff check .`, `ruff format --check .`, and `uv lock --check` passed.
- `python -m unittest discover -s tests -v`: **all five tests passed**, including CPU integration with HF network access disabled.
- `llmbench plan --stage full` identified the three tasks, correct splits, and 57 MMLU subjects.
- `llmbench doctor` passed for the CPU profile. No HF token was configured in the validation environment.
- Downloaded and loaded three real public data sources: MMLU abstract_algebra test with 100 examples, HellaSwag validation with 10042, and ARC-Challenge test with 1172. Checked choices, targets, and dataset fingerprints. Commits are recorded in [public-task-validation.json](public-task-validation.json). All 57 MMLU task templates were parsed; this data-loading check did not download all other 56 subjects.

## Integration-test coverage

The test constructs a **randomly initialized tiny Llama**, a tokenizer, and two synthetic multiple-choice questions locally. It downloads no target weights. It calls real Hugging Face HFLM and harness log-likelihood scoring and checks metrics and per-example outputs.

The complete wrapper is also exercised using explicitly substituted local fixture data: three task groups, raw result and sample files, summaries, skipping verified tasks on resume, rejection of changed settings, lock cleanup, error extraction, and submission/report packaging. Oversized inputs are rejected explicitly. Unit tests also check sample-weighted MMLU, invalid configurations, artifact tampering, and comparisons.

These are software correctness tests, not capability evaluations of Llama-3.2-1B. Random-model scores are not presented as example benchmark results.

## Checks still required on the student's target environment

- Downloading `meta-llama/Llama-3.2-1B-Instruct` with approved access and generating real text.
- Smoke, quick, and full target-model scores and GPU resource usage.
- CUDA 12.8, NF4 quantization, and the specific NVIDIA driver/GPU combination.
- Full execution on Linux or WSL2. Scripts and CI configuration are supplied, but initial local functional validation used Windows CPU.
- Remote GitHub Actions status. The workflow is included but has not been pushed and executed remotely.

Assess the student's own manifest, raw results, per-example logs, and report.

## English documentation revision

All tracked student and instructor materials, example comments, and the report template are in English. The documentation revision was checked for remaining Han characters and broken local Markdown links, and the source archive was rebuilt from the updated Git commit. Runtime code and benchmark configuration were unchanged by this revision.
