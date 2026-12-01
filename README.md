# Small LLM Benchmark Starter

A student project for running **`meta-llama/Llama-3.2-1B-Instruct`** locally and evaluating it on **MMLU, HellaSwag, and ARC-Challenge**. The goal is a reproducible experiment with interpretable results and error analysis. The default assignment requires inference only; no model training is needed.

Llama 2 is a model family with 7B, 13B, and 70B variants; its name does not mean two billion parameters. This project uses the smaller Llama 3.2 1B Instruct model, which accepts text and generates text.

## What students must complete

1. Generate text on their own machine and save a deployment record.
2. Pass smoke and quick checks, then complete full evaluations on all three datasets.
3. Explain the metrics, analyze at least 15 incorrect predictions, and write a 3–5 page report.
4. Submit code, configuration, environment and model versions, per-example outputs, result tables, and the report. See the [deliverables checklist](docs/DELIVERABLES.md).

## The three benchmarks

| Dataset | Main capability | Evaluation split | Primary metric |
|---|---|---|---|
| MMLU | Knowledge and reasoning across 57 subjects | test | Accuracy, weighted by example count |
| HellaSwag | Selecting a plausible continuation of an event | validation | Normalized accuracy |
| ARC-Challenge | Reasoning about school-level science questions | test | Normalized accuracy |

The default protocol is **zero-shot, with the model's chat template, using conditional log-likelihood to select an answer**. Scores do not depend on randomly generating an answer letter. This is a consistent teaching protocol; its results are not directly comparable to papers or tools using different few-shot settings or prompts. See [DATASETS.md](docs/DATASETS.md) and [EXPERIMENT.md](docs/EXPERIMENT.md) for sources and scoring details.

## Set up the environment

Recommended: Linux or WSL2, an NVIDIA GPU, and Python 3.11. The model's FP16 weights occupy approximately 2.5 GB, with additional memory required for inference. For planning, allow 6–8 GB or more of GPU memory, 16 GB of system RAM, and at least 15 GB of free disk space. These are estimates; use `doctor` and actual run records to check your machine. A CPU profile is available, but full evaluation will be substantially slower. This starter does not provide an Apple MPS profile.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands from the repository root:

```bash
# Linux / WSL2: install the locked CUDA 12.8 PyTorch and evaluation dependencies
bash scripts/setup.sh cuda
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.\scripts\setup.ps1 -Device cuda
.\.venv\Scripts\Activate.ps1
```

For CPU use, replace `cuda` with `cpu` and add `--config configs/llama-1b-cpu.toml` to subsequent `doctor`, `chat`, and `benchmark` commands. The CUDA profile requires a driver compatible with the selected wheel. The CUDA version shown by `nvidia-smi` is not the version of the installed PyTorch build. See [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md). Dependencies are fixed in `uv.lock`; avoid arbitrary package upgrades during the assignment.

## Run the complete workflow

After activating the environment, the following commands work on both Linux and Windows.

```bash
# 1. Inspect the tasks and workload without downloading the model
llmbench plan --stage smoke

# 2. Request access on the HF model page, then sign in interactively
hf auth login

# 3. Check dependencies, CUDA, and access; only the small config.json is downloaded
llmbench doctor --check-access

# 4. Download and load the model locally, then save one real generation
llmbench chat --prompt "Explain what a language model does in three sentences." --out runs/deployment.json

# 5. Smoke check: two examples from one MMLU subject and each other dataset; six total
llmbench benchmark --stage smoke --out runs/smoke

# 6. Quick check: 20 examples per MMLU subject and 20 from each other task
llmbench benchmark --stage quick --out runs/quick

# 7. Final evaluation: all 57 MMLU subjects and both other complete evaluation splits
llmbench benchmark --stage full --out runs/full

# 8. Review the summary and extract up to 30 errors per benchmark for analysis
llmbench summarize runs/full
llmbench errors runs/full --limit 30

# 9. Create a submission directory, then complete its report and error analysis
llmbench package runs/full --out submissions/student-final --deployment runs/deployment.json
```

Request access on the [official Meta model page](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct). Sign in with the same Hugging Face account that received access. The first evaluation also downloads the public datasets. No paid model API account is needed. Keep model weights and access tokens out of the repository.

After an interruption, repeat the **same command** with `--resume`:

```bash
llmbench benchmark --stage full --out runs/full --resume
```

Recovery happens at the benchmark level: completed benchmarks are skipped after their artifact hashes are verified; an interrupted benchmark restarts. All 57 MMLU subjects form one completion unit. Use a new output directory after changing configuration, code, Python, or dependencies. Use a new run after hardware or driver changes as well, so performance records remain consistent.

## Find the results

```text
runs/full/
  manifest.json            # Model/dataset commits, config, environment, hardware, hashes
  effective-config.toml    # The complete effective configuration
  uv.lock                  # Copy of the repository dependency lock
  mmlu.json                # Raw harness metrics and actual counts for every subject
  hellaswag.json
  arc_challenge.json
  samples/*.jsonl          # Questions, choice scores, correctness, and example hashes
  summary.csv              # Result table for the report
  summary.md               # Readable result table
  summary.json
  error_analysis.json      # Created by errors; students add their own analysis
  run.log
```

Smoke and quick results are permanently labeled `partial=true` and do not satisfy the full benchmark requirement. No model scores are prefilled: capability results must come from actual model runs.

## Extensions and maintenance

Optional controlled experiments compare FP16 with NF4, or the chat template with raw prompts. Profiles are provided in `configs/`; see [EXPERIMENT.md](docs/EXPERIMENT.md) for fair comparisons. Complete the baseline first.

```bash
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
```

Lightweight unit tests require neither model weights nor network access. With evaluation dependencies installed, an additional CPU integration test constructs a random tiny Llama and exercises real multiple-choice scoring. CI does not download gated weights. See [VALIDATION.md](docs/VALIDATION.md) for completed checks and remaining validation work.

Instructors can use [TEACHING.md](docs/TEACHING.md) to schedule and assess the assignment. Repository code is MIT-licensed; models and datasets retain their own terms. See [PUBLISHING.md](docs/PUBLISHING.md) to publish your own GitHub starter repository.
