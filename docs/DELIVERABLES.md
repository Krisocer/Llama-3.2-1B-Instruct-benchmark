# Student submission checklist

Goal: an instructor using another compatible machine should be able to follow your instructions and obtain interpretable, comparable results.

## Required artifacts

- A repository URL or complete source archive. Identify the source git commit and retain `uv.lock` and the configuration used for the experiment.
- `runs/deployment.json`: at least one real local text-generation record. Document the model, revision, hardware, precision, and generation speed.
- **Full** evaluation artifacts for all three datasets: `manifest.json`, three raw result JSON files, `samples/*.jsonl`, `summary.csv`, `summary.json`, and `summary.md`.
- Analysis of at least 15 incorrect predictions, preferably five per benchmark. If a benchmark has fewer than five errors, analyze all of them and make up the total using the others. For each example, include task/doc_id/hash, the correct answer, the model's choice or candidate scores, an error category, and your own explanation.
- A 3–5 page report, or a comparable Markdown document, using the [report template](../templates/REPORT.md). Include results, commands, interpretation, and limitations; screenshots alone are insufficient.
- Exact reproduction commands from installation to final results, including configuration paths, stages, and output directories. Record problems and their solutions.

## Create the submission directory

```bash
llmbench errors runs/full --limit 30
llmbench package runs/full --out submissions/student-final --deployment runs/deployment.json
```

Packaging verifies artifact hashes and copies raw results and per-example logs. It excludes weights, caches, credentials, arbitrary run files, and `.env` files. It also copies a blank `REPORT.md`; **you must still complete the report and the TODO fields in error_analysis.json**. File hashes in `submission.json` describe packaging time. Editing your analysis afterward changes those hashes; document which analysis files you edited. Leave the three raw result files and per-example logs unchanged.

Partial runs can be packaged for progress reviews, but `partial=true` does not satisfy final assessment. Evaluation writes `effective-config.toml` and copies the repository lock file; packaging includes both. The `--deployment` option adds the generation record. Submit source separately or provide its repository commit. Every reported score must be traceable to raw results.

Keep model weights, the HF cache, access tokens, passwords, virtual environments, and system logs out of the submission. Check dataset terms before publicly sharing question text. Run outputs are excluded by `.gitignore`; submit them through the instructor's designated private channel.

## Acceptance criteria

All three full evaluation splits are complete. MMLU covers 57 subjects and is weighted by actual example counts. Reported scores match the CSV. Versions and configuration are recorded. Error analysis demonstrates independent reasoning. The student can explain zero-shot evaluation, chat templates, log-likelihood, and acc versus acc_norm. **Passing does not require reaching a predetermined model score.**
