# Experiment protocol and essential concepts

## Research questions

Can a roughly one-billion-parameter text model run reliably on local hardware? How does it perform on subject knowledge, event commonsense, and science reasoning? Which questions does it get wrong, and what resources does evaluation require? Students are not required to outperform other models or fine-tune the model.

The model is `meta-llama/Llama-3.2-1B-Instruct`. Defaults are FP16, batch size 1, zero-shot evaluation, the tokenizer's chat template, a 4096-token context limit, seed 42, and a single process. The protocol uses no external search, retrieval augmentation, training, hosted model API, or model-based judge.

## From model probabilities to scores

A language model assigns probabilities to the next token. For a candidate answer containing multiple tokens, the evaluator sums their conditional log probabilities and selects the highest-scoring candidate.

```text
score(answer | question) = sum(log P(answer_token_i | question, previous_answer_tokens))
prediction = argmax_candidate(score)
accuracy = number_of_correct_predictions / number_of_evaluated_examples
```

The MMLU template lists choices in the prompt and scores A/B/C/D continuations. HellaSwag and ARC templates score candidate answer text. Both report `acc` and `acc_norm`: normalized accuracy divides candidate scores by the answer length as defined by the harness before selecting a winner. Length units need not be identical across tasks. This repository uses the pinned implementation without substituting a different normalization. Report MMLU `acc` and HellaSwag/ARC `acc_norm` as primary metrics; other metrics remain in the raw JSON files.

For example, if A/B/C/D have conditional log probabilities of -4, -1, -3, and -2, the prediction is B. Higher is better: -1 exceeds -4. The model does not need to generate an explanation, and the evaluator does not extract a letter from free-form text. The `chat` generation demo checks deployment separately from benchmark scoring.

## Workload and statistics

| Stage | MMLU | HellaSwag | ARC-Challenge | Purpose |
|---|---|---|---|---|
| smoke | First 2 abstract_algebra examples | First 2 examples | First 2 examples | Check the pipeline |
| quick | First 20 examples in each of 57 subjects | First 20 examples | First 20 examples | Debug and estimate resources |
| full | Complete test split across 57 subjects | Complete validation split | Complete test split | Final results |

The limit applies **per subtask**. Quick MMLU evaluates up to 1140 examples, not 20 in total. Smoke and quick stages use fixed prefixes for debugging; these are not representative random samples. Common full versions contain approximately 14042, 10042, and 1172 examples respectively. The actual `n-samples` values and pinned dataset versions are authoritative.

The primary MMLU score is weighted by example count: `sum(subject_accuracy * subject_N) / sum(subject_N)`. The summary also retains the equally weighted `subject_macro`; these quantities must not be confused. The three benchmarks are reported separately rather than combined into an unexplained overall score. Approximate 95% Wilson intervals assume independent Bernoulli examples. Related questions may violate that assumption; these intervals do not establish statistical significance or generalization guarantees.

Uniform guessing on a four-choice question has an expected accuracy of 25%. Some ARC questions may have different numbers of choices, so 25% is not automatically an exact baseline for the entire ARC split. Very small samples can produce unusually high or low scores by chance.

## Reproducibility records

Each new run resolves and records immutable Hub commits for the model and all three datasets. Task templates come from `lm_eval==0.4.13`. Model weights are cached locally and inference runs on the local machine. Initial downloads require network access. Cached evaluation can use `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1`, provided all required files at the recorded commits are available. Creating a new run still uses Hub APIs to resolve revisions; fully offline creation is not implemented. A cached `--resume` can work offline.

Resume checks the configuration, code, package versions, Python version, and SHA256 hashes of completed artifacts, and reuses the original model and dataset pins. GPU, driver, and operating-system changes are outside the strict resume fingerprint; start a new run after those changes. A fixed seed does not guarantee bitwise equality across hardware, CUDA versions, or precision settings.

To reproduce an older run, set `[model].revision` to its recorded `pins.model` and add the following to a new configuration:

```toml
[datasets]
mmlu = "SHA recorded for cais/mmlu in the old manifest"
hellaswag = "SHA recorded for Rowan/hellaswag in the old manifest"
arc_challenge = "SHA recorded for allenai/ai2_arc in the old manifest"
```

The context limit covers both the question and candidate answer. This starter rejects oversized log-likelihood requests instead of allowing silent left truncation. Increasing `max_length` changes the experiment configuration and requires a new output directory.

## Optional controlled experiment

1. Complete the full baseline with `configs/llama-1b.toml`.
2. Choose one variable: disable the chat template with `configs/llama-1b-raw.toml`, or use NF4 quantization with `configs/llama-1b-nf4.toml`.
3. Fix model and dataset commits, few-shot settings, seed, stage, device, and examples. For NF4, install `uv sync --frozen --extra eval --extra cuda --extra quant --extra dev`, then reactivate the environment. Adding dependencies changes the run fingerprint and prevents resuming the old run, so finish it first.
4. Run into a new directory, for example `llmbench benchmark --config configs/llama-1b-raw.toml --stage full --out runs/full-raw`.
5. Run `llmbench compare runs/full runs/full-raw --out runs/comparison.json`.

The comparison command checks stages, dataset commits, example IDs, and hashes, and saves both configurations and score differences. Students must inspect potential confounders themselves. It does not claim statistical significance. Installing all planned dependencies before formal experiments makes environment management easier. If the model's main branch changes, explicitly pin the earlier model SHA in the comparison configuration.

## Limits on interpretation

These tasks are predominantly English and do not establish performance in other languages. Multiple-choice scores do not fully measure dialogue quality, factual reliability, safety, or open-ended reasoning. Training-data contamination may affect scores and is not audited here. Chat formatting, zero-shot settings, precision, and task templates all influence results. Model-card or leaderboard scores are not grading targets. Distinguish missing knowledge, reasoning mistakes, ambiguous questions, answer-length effects, and prompt sensitivity; do not infer a broad capability from a single question.

Per-task time includes dataset preparation and request construction. A first run is not a pure inference-speed measurement. Peak GPU memory measures PyTorch allocated memory and excludes some driver allocations and other processes. The deployment demo's tokens/s describes one generation, excluding loading time; it is not directly comparable to multiple-choice evaluation throughput.
