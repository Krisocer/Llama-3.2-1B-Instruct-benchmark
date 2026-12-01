"""Summaries and evidence files for a student hand-in."""

import csv
import json
import math
import shutil
from pathlib import Path

from .core import TASKS, canonical, file_hash, now, read_json, weighted_mmlu, write_json


def wilson(p, n):
    z = 1.959963984540054
    scale = 1 + z * z / n
    center = (p + z * z / (2 * n)) / scale
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / scale
    return [max(0, center - half), min(1, center + half)]


def verify_artifacts(out, manifest):
    for value in manifest["completed"].values():
        for relative, expected in value["files"].items():
            path = out / relative
            if not path.is_file() or file_hash(path) != expected:
                raise ValueError(f"Missing or modified evaluation artifact: {path}")


def summarize(out):
    out = Path(out)
    manifest = read_json(out / "manifest.json")
    verify_artifacts(out, manifest)
    rows = []
    for name, definition in TASKS.items():
        if name not in manifest["completed"]:
            continue
        result = read_json(out / f"{name}.json")
        if name == "mmlu":
            entry = weighted_mmlu(result["results"], result["n-samples"])
            expected = 1 if manifest["stage"] == "smoke" else 57
            if entry["subject_count"] != expected:
                raise ValueError(f"Expected {expected} MMLU subjects for this stage")
        else:
            entry = {
                "score": float(result["results"][name][definition["metric"]]),
                "n": int(result["n-samples"][name]["effective"]),
            }
        if entry["n"] <= 0 or not 0 <= entry["score"] <= 1:
            raise ValueError(f"Invalid score/count for {name}")
        completed = manifest["completed"][name]
        rows.append(
            {
                "benchmark": name,
                "metric": definition["metric"].split(",")[0],
                **entry,
                "ci95_wilson_approx": wilson(entry["score"], entry["n"]),
                "split": definition["split"],
                "seconds": completed["seconds"],
                "peak_allocated_gib": completed["peak_allocated_gib"],
            }
        )
    summary = {
        "stage": manifest["stage"],
        "partial": manifest["partial"],
        "complete": len(rows) == 3,
        "model": manifest["config"]["model"]["id"],
        "model_revision": manifest["pins"]["model"],
        "rows": rows,
        "protocol": manifest["config"]["evaluation"],
        "note": "Wilson intervals assume independent Bernoulli examples; approximate only. "
        "MMLU score is sample-weighted over evaluated subjects. "
        "Task time includes data/request preparation; not pure model throughput.",
    }
    write_json(out / "summary.json", summary)
    fields = [
        "benchmark",
        "metric",
        "score",
        "n",
        "ci95_low",
        "ci95_high",
        "seconds",
        "peak_allocated_gib",
    ]
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **{k: row[k] for k in fields if k in row},
                    "ci95_low": row["ci95_wilson_approx"][0],
                    "ci95_high": row["ci95_wilson_approx"][1],
                }
            )
    lines = [
        "# Benchmark results",
        "",
        f"Model: `{summary['model']}`",
        f"Revision: `{summary['model_revision']}`",
        "",
        f"Stage: **{summary['stage']}**; partial={summary['partial']}; "
        f"all three finished={summary['complete']}",
        "",
        "| Benchmark | Metric | Score (%) | N | Approx. 95% CI (%) | Seconds | Peak GiB |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for row in rows:
        lo, hi = row["ci95_wilson_approx"]
        peak = row["peak_allocated_gib"]
        lines.append(
            f"| {row['benchmark']} | {row['metric']} | {100 * row['score']:.2f} | "
            f"{row['n']} | {100 * lo:.2f}–{100 * hi:.2f} | {row['seconds']:.1f} | "
            f"{peak:.2f} |"
            if peak is not None
            else f"| {row['benchmark']} | {row['metric']} | {100 * row['score']:.2f} | "
            f"{row['n']} | {100 * lo:.2f}–{100 * hi:.2f} | {row['seconds']:.1f} | N/A |"
        )
    lines += [
        "",
        summary["note"],
        "",
        "Protocol:",
        "",
        "```json",
        canonical(summary["protocol"]),
        "```",
        "",
        "Scores use official harness task templates at pinned dataset revisions. "
        "This is a local zero-shot teaching protocol, not a reproduction of Meta's paper.",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def extract_errors(out, limit=30):
    out = Path(out)
    if (out / "error_analysis.json").exists():
        raise ValueError("error_analysis.json already exists; preserve your written analysis first")
    manifest = read_json(out / "manifest.json")
    verify_artifacts(out, manifest)
    selected, per_benchmark = [], {name: 0 for name in TASKS}
    for path in sorted((out / "samples").glob("*.jsonl")):
        benchmark = "mmlu" if path.stem.startswith("mmlu_") else path.stem
        if benchmark not in TASKS:
            continue
        metric = TASKS[benchmark]["metric"].split(",")[0]
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get(metric) == 0 and per_benchmark[benchmark] < limit:
                    selected.append(
                        {
                            "benchmark": benchmark,
                            "task": path.stem,
                            "doc_id": row.get("doc_id"),
                            "doc": row.get("doc"),
                            "target": row.get("target"),
                            "choice_scores": row.get("filtered_resps"),
                            "metric": metric,
                            "doc_hash": row.get("doc_hash"),
                            "student_error_type": "TODO",
                            "student_analysis": "TODO",
                        }
                    )
                    per_benchmark[benchmark] += 1
    write_json(
        out / "error_analysis.json",
        {
            "selection": "First errors by sorted task and doc order; "
            "not a representative random sample",
            "counts": per_benchmark,
            "examples": selected,
        },
    )
    return per_benchmark


def compare(left, right, out):
    a, b = summarize(left), summarize(right)
    ma = read_json(Path(left) / "manifest.json")
    mb = read_json(Path(right) / "manifest.json")
    if a["stage"] != b["stage"] or ma["pins"]["datasets"] != mb["pins"]["datasets"]:
        raise ValueError("Comparison requires the same stage and pinned datasets")
    if not a["complete"] or not b["complete"]:
        raise ValueError("Both runs must finish all three benchmarks")

    # A paired comparison requires exactly the same task and doc hashes, not just equal N.
    def sample_identity(root):
        pairs = {}
        for p in sorted((Path(root) / "samples").glob("*.jsonl")):
            pairs[p.stem] = [
                (r["doc_id"], r.get("doc_hash"))
                for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())
            ]
        return pairs

    if sample_identity(left) != sample_identity(right):
        raise ValueError("Runs do not contain the same evaluated examples")
    rows = [
        {
            "benchmark": x["benchmark"],
            "left": x["score"],
            "right": y["score"],
            "delta_percentage_points": 100 * (y["score"] - x["score"]),
        }
        for x, y in zip(a["rows"], b["rows"], strict=True)
    ]
    comparison = {
        "left": str(left),
        "right": str(right),
        "rows": rows,
        "left_config": ma["config"],
        "right_config": mb["config"],
        "note": "Descriptive differences only; no significance claim. "
        "Inspect configs for confounders before interpreting.",
    }
    write_json(out, comparison)
    return comparison


def package_run(run, destination, deployment=None):
    """Copy evidence without weights, cached datasets, credentials, or arbitrary run files."""
    run, destination = Path(run), Path(destination)
    if run.resolve() == destination.resolve() or run.resolve() in destination.resolve().parents:
        raise ValueError("Submission destination must be outside the run directory")
    summary = summarize(run)
    if not summary["complete"]:
        raise ValueError("Finish all three benchmarks before packaging")
    if destination.exists():
        raise ValueError("Submission destination already exists")
    destination.mkdir(parents=True)
    for name in (
        "manifest.json",
        "summary.json",
        "summary.csv",
        "summary.md",
        "mmlu.json",
        "hellaswag.json",
        "arc_challenge.json",
        "error_analysis.json",
        "effective-config.toml",
        "uv.lock",
    ):
        path = run / name
        if path.exists():
            shutil.copy2(path, destination / name)
    # Standard harness per-sample logs contain copyrighted dataset examples. Keep hand-in local;
    # public sharing must follow each dataset's terms (documented in DATASETS.md).
    shutil.copytree(run / "samples", destination / "samples")
    if deployment:
        record = read_json(deployment)
        if record.get("model") != summary["model"] or "response" not in record:
            raise ValueError("Deployment record must be a chat output for the evaluated model")
        write_json(destination / "deployment.json", record)
    write_json(
        destination / "submission.json",
        {
            "created_at": now(),
            "stage": summary["stage"],
            "partial": summary["partial"],
            "report_required": True,
            "files": {
                str(p.relative_to(destination)).replace("\\", "/"): file_hash(p)
                for p in destination.rglob("*")
                if p.is_file()
            },
        },
    )
    template = Path(__file__).parents[2] / "templates" / "REPORT.md"
    if template.is_file():
        shutil.copy2(template, destination / "REPORT.md")
    return {
        "destination": str(destination),
        "stage": summary["stage"],
        "next": "Fill REPORT.md and student analyses; a partial run is not a final benchmark.",
    }
