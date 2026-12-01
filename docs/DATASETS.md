# The three text benchmarks

All tasks use the templates, preprocessing, and scoring functions from EleutherAI lm-evaluation-harness 0.4.13. This repository injects dataset revisions before loading tasks and summarizes completed results; it does not rewrite benchmark questions. Hugging Face datasets handles downloads, and inference runs locally.

| Task | Data source | Evaluation split | Primary metric |
|---|---|---|---|
| MMLU | `cais/mmlu`, 57 subject configurations | test; dev may supply few-shot examples | acc |
| HellaSwag | `Rowan/hellaswag` | Public labeled validation split | acc_norm |
| ARC-Challenge | `allenai/ai2_arc`, ARC-Challenge configuration | test | acc_norm |

MMLU examines knowledge across academic subjects. HellaSwag tests plausible continuations of everyday activities; although some source material comes from video descriptions, this experiment uses text inputs only. ARC-Challenge contains science questions requiring knowledge and reasoning. These complementary tasks do not constitute a complete evaluation of every model capability. HellaSwag validation is used because it is the public labeled split selected by the harness.

Use smoke and quick stages for pipeline checks. Select experimental settings using appropriate public development or validation data, then fix the protocol before formal test evaluation. Repeatedly choosing prompts based on full test scores and reporting the best one does not produce an unbiased test estimate. Write down hypotheses before optional extensions.

Raw datasets are not bundled. Per-example outputs may contain benchmark questions. A private submission to an instructor differs from public redistribution: check dataset cards, original sources, and their terms before publishing examples. The repository's MIT license covers its code, not model weights, questions, or third-party data.

## Primary sources

- MMLU: [paper and authors' repository](https://github.com/hendrycks/test), [HF dataset card](https://huggingface.co/datasets/cais/mmlu).
- HellaSwag: [authors' project](https://rowanzellers.com/hellaswag/), [HF dataset card](https://huggingface.co/datasets/Rowan/hellaswag).
- ARC: [official AI2 page](https://allenai.org/data/arc), [HF dataset card](https://huggingface.co/datasets/allenai/ai2_arc).
- Pinned task implementations: [MMLU](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13/lm_eval/tasks/mmlu), [HellaSwag](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13/lm_eval/tasks/hellaswag), [ARC](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13/lm_eval/tasks/arc).
- Model: [Meta Llama 3.2 1B Instruct model card and license](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct).

For each run, use its `manifest.json`, `n-samples`, and recorded commits to identify exact data versions and counts.
