# Local Llama 3.2 1B Text Evaluation Report

Name: TODO | Date: TODO | Repository / commit: TODO

## 1. Goals and hypotheses

TODO: Explain in your own words what the deployment check and each benchmark investigate. State your expectations about model strengths and weaknesses before running the experiment.

## 2. Environment and experimental settings

| Item | Actual value |
|---|---|
| Operating system / Python | TODO |
| CPU / system RAM / GPU / GPU memory / driver | TODO |
| torch / transformers / lm_eval | TODO |
| Model ID / immutable commit | TODO |
| Three dataset commits | TODO |
| Precision / batch size / max_length | TODO |
| Few-shot count / chat template / seed | TODO |
| Stage / actual example counts | TODO |

Reproduction commands, including installation and the full run:

```bash
# TODO: Include the exact commands you actually executed.
```

## 3. Deployment check

TODO: Include an excerpt of the generated response from deployment.json, generated token count, elapsed time, and tokens/s. State whether model-loading time was excluded. Describe any installation or access issues and how you resolved them.

## 4. Full benchmark results

| Dataset | Metric | Score (%) | N | Task seconds | Peak allocated GiB |
|---|---|---:|---:|---:|---:|
| MMLU | acc, weighted by example count | TODO | TODO | TODO | TODO |
| HellaSwag | acc_norm | TODO | TODO | TODO | TODO |
| ARC-Challenge | acc_norm | TODO | TODO | TODO | TODO |

TODO: Fill this table from summary.csv. Explain weighted MMLU versus subject_macro, and acc versus acc_norm. Timing includes data preparation and must not be presented as pure inference throughput.

## 5. Error analysis

Analyze at least 15 incorrect predictions. Consider missing knowledge, reasoning errors, ambiguous questions, prompt-format sensitivity, and answer-length effects. Present possible causes as hypotheses unless you have evidence for them.

| Task / doc_id / hash | Correct answer | Model choice / candidate scores | Error category | Analysis and evidence |
|---|---|---|---|---|
| TODO | TODO | TODO | TODO | TODO |

Include complete details in `error_analysis.json`. TODO: Describe recurring patterns and identify conclusions that need more evidence.

## 6. Controlled experiment (optional)

TODO: State the single changed variable, fixed conditions, both score sets, and resource differences. Attach comparison.json. If you did not run an extension, write "Not performed."

## 7. Limitations and conclusions

TODO: Discuss language coverage, multiple-choice evaluation versus dialogue, possible contamination, prompt and precision sensitivity, sample size, and related questions. Explain which expectations were supported and propose the most useful next experiment.

## 8. Submission index

- TODO: Locate the source commit, configuration, lock file, deployment.json, manifest, three raw result files, samples, summaries, and error analysis.
- TODO: Distinguish original machine outputs from analysis files you edited afterward.
