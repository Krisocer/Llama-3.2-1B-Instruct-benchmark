"""Configuration and provenance; this module needs only Python 3.11+."""

import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
import tomllib
from datetime import UTC, datetime
from pathlib import Path

TASKS = {
    "mmlu": {"dataset": "cais/mmlu", "metric": "acc,none", "split": "test"},
    "hellaswag": {"dataset": "Rowan/hellaswag", "metric": "acc_norm,none", "split": "validation"},
    "arc_challenge": {"dataset": "allenai/ai2_arc", "metric": "acc_norm,none", "split": "test"},
}
STAGES = {"smoke": 2, "quick": 20, "full": None}
PACKAGES = (
    "torch",
    "transformers",
    "lm_eval",
    "datasets",
    "accelerate",
    "huggingface-hub",
    "tokenizers",
    "bitsandbytes",
    "numpy",
    "pyarrow",
    "safetensors",
)


def now():
    return datetime.now(UTC).isoformat()


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    if callable(value):
        return f"{value.__module__}.{value.__qualname__}"
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, default=json_default, allow_nan=False
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(canonical(value) + "\n", encoding="utf-8")
    temp.replace(path)


def source_hash():
    return digest({p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))})


def versions():
    result = {}
    for name in PACKAGES:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def environment():
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions(),
    }
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        info["git_dirty"] = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        info["git_commit"] = None
    return info


def load_config(path):
    with Path(path).open("rb") as f:
        raw = tomllib.load(f)
    if set(raw) - {"model", "evaluation", "datasets"}:
        raise ValueError("Unknown top-level config key")
    model = {
        "id": "meta-llama/Llama-3.2-1B-Instruct",
        "revision": "main",
        "device": "cuda:0",
        "dtype": "float16",
        "quantization": "none",
        "max_length": 4096,
    }
    evaluation = {"num_fewshot": 0, "apply_chat_template": True, "batch_size": 1, "seed": 42}
    for section, defaults in (("model", model), ("evaluation", evaluation)):
        values = raw.get(section, {})
        if not isinstance(values, dict) or set(values) - set(defaults):
            raise ValueError(f"Unknown or invalid {section} config key")
        defaults.update(values)
    for key in ("id", "revision", "device", "dtype", "quantization"):
        if not isinstance(model[key], str) or not model[key].strip():
            raise ValueError(f"model.{key} must be a nonempty string")
    if model["dtype"] not in ("float16", "bfloat16", "float32"):
        raise ValueError("dtype must be float16, bfloat16 or float32")
    if model["quantization"] not in ("none", "nf4"):
        raise ValueError("quantization must be none or nf4")
    if model["device"] != "cpu" and not model["device"].startswith("cuda"):
        raise ValueError("This starter supports cpu and cuda[:index]")
    if model["device"] == "cpu" and (
        model["dtype"] != "float32" or model["quantization"] != "none"
    ):
        raise ValueError("CPU profile requires float32 and quantization=none")
    for section, key, minimum in (
        (model, "max_length", 128),
        (evaluation, "batch_size", 1),
        (evaluation, "num_fewshot", 0),
        (evaluation, "seed", 0),
    ):
        value = section[key]
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if type(evaluation["apply_chat_template"]) is not bool:
        raise ValueError("apply_chat_template must be true or false")
    dataset_revisions = {name: "main" for name in TASKS}
    overrides = raw.get("datasets", {})
    if not isinstance(overrides, dict) or set(overrides) - set(TASKS):
        raise ValueError("Unknown datasets config key")
    dataset_revisions.update(overrides)
    if any(not isinstance(v, str) or not v.strip() for v in dataset_revisions.values()):
        raise ValueError("Dataset revisions must be nonempty strings")
    return {"model": model, "evaluation": evaluation, "datasets": dataset_revisions}


def plan(config, stage):
    return {
        "stage": stage,
        "partial": stage != "full",
        "config": config,
        "benchmarks": [
            {
                "name": name,
                **details,
                "limit_per_subtask": STAGES[stage],
                "subtasks": 1 if stage == "smoke" or name != "mmlu" else 57,
            }
            for name, details in TASKS.items()
        ],
        "scoring": "multiple-choice conditional log-likelihood; no sampled generation",
    }


def fingerprint(config, stage):
    return digest(
        {
            "config": config,
            "stage": stage,
            "code": source_hash(),
            "packages": versions(),
            "python": platform.python_version(),
        }
    )


def write_effective_config(path, config):
    lines = []
    for section, values in config.items():
        lines.append(f"[{section}]")
        lines.extend(
            f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in values.items()
        )
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def weighted_mmlu(results, counts):
    subjects = [k for k in results if k.startswith("mmlu_") and "acc,none" in results[k]]
    pairs = [(float(results[k]["acc,none"]), int(counts[k]["effective"])) for k in subjects]
    if not pairs or any(n <= 0 or not math.isfinite(score) for score, n in pairs):
        raise ValueError("Missing/invalid MMLU subject results or sample counts")
    total = sum(n for _, n in pairs)
    return {
        "score": sum(score * n for score, n in pairs) / total,
        "n": total,
        "subject_macro": sum(score for score, _ in pairs) / len(pairs),
        "subject_count": len(pairs),
    }
