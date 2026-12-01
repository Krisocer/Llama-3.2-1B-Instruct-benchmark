# Instructor guide and assessment

Suggested duration: one to two weeks. Prior experience training language models is not required.

| Stage | Student activity | Concepts to explain | Evidence |
|---|---|---|---|
| Days 1–2 | Install, request model access, run doctor and chat | Parameter counts, tokens, inference versus training | Environment record and deployment.json |
| Days 3–4 | Run smoke and quick, inspect one per-example log | Log-likelihood, few-shot settings, chat templates | Progress results and issue log |
| Days 5–7 | Fix the protocol and run full evaluation | Splits, sample sizes, acc versus acc_norm | Raw results and summaries |
| Days 8–10 | Analyze errors, write the report, optionally run an extension | Evidence, confounders, limits on conclusions | At least 15 error analyses and final report |

Suggested grading: deployment and reproducibility 25%, correct and complete evaluation 30%, analysis and explanation 30%, submission quality 15%. Avoid grading absolute model accuracy, which can encourage selective reporting.

Possible oral assessment questions:

- Why does "Llama 2" not mean a two-billion-parameter model?
- Why does HellaSwag use the validation split?
- Why are two smoke examples insufficient for a capability claim?
- How is an answer selected without generating A/B/C/D?
- Why should scores from raw prompts and chat templates be compared under controlled conditions?
- Can one MMLU subject be presented as a complete MMLU evaluation?

Inspect `manifest.partial=false`, completion of all three benchmarks, all 57 MMLU subjects, raw `n-samples`, weighted aggregation, traceable error IDs/hashes, and reproduction commands with the lock file. Ask the student to explain a prediction using its candidate scores to verify that they understand the workflow.

If access is still pending, accept environment checks and the offline tiny Llama integration test as interim work. Require the explicit label "Target model not yet evaluated." Random tiny Llama test outputs must not be presented as the target model's capability results.
