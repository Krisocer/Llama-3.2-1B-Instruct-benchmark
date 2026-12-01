"""A thin, revision-pinned adapter around lm-evaluation-harness."""

import contextlib
import importlib.metadata
import logging
import os
import shutil
import time
from pathlib import Path

from .core import (
    STAGES,
    TASKS,
    canonical,
    environment,
    file_hash,
    fingerprint,
    now,
    plan,
    read_json,
    write_effective_config,
    write_json,
)


def require_eval():
    for name in ("torch", "transformers", "lm_eval"):
        try:
            importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError('Install runtime first: pip install -e ".[eval]"') from exc


def resolve_pins(config):
    from huggingface_hub import HfApi

    api = HfApi()
    model = config["model"]
    if Path(model["id"]).exists():
        raise ValueError("Benchmark profiles require a Hub model ID for immutable revision pinning")
    return {
        "model": api.model_info(model["id"], revision=model["revision"]).sha,
        "datasets": {
            v["dataset"]: api.dataset_info(v["dataset"], revision=config["datasets"][name]).sha
            for name, v in TASKS.items()
        },
    }


def task_configs(name, stage, pins):
    """Use harness templates, but resolve dataset revisions before task instantiation."""
    import lm_eval
    from lm_eval.tasks._yaml_loader import load_yaml

    root = Path(lm_eval.__file__).parent / "tasks"
    if name == "mmlu":
        paths = sorted((root / "mmlu" / "default").glob("mmlu_*.yaml"))
        if len(paths) != 57:
            raise RuntimeError(
                f"Expected 57 MMLU subjects, found {len(paths)}; check harness version"
            )
        if stage == "smoke":
            paths = [root / "mmlu" / "default" / "mmlu_abstract_algebra.yaml"]
    elif name == "hellaswag":
        paths = [root / "hellaswag" / "hellaswag.yaml"]
    else:
        paths = [root / "arc" / "arc_challenge.yaml"]
    configs = []
    for path in paths:
        cfg = load_yaml(path)
        cfg["dataset_kwargs"] = {
            **cfg.get("dataset_kwargs", {}),
            "revision": pins["datasets"][TASKS[name]["dataset"]],
        }
        configs.append(cfg)
    return configs


def make_model(config, revision):
    import torch
    from lm_eval.models.huggingface import HFLM

    m, e = config["model"], config["evaluation"]
    if m["device"].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Install CUDA PyTorch or use configs/llama-1b-cpu.toml"
        )
    kwargs = {}
    if m["quantization"] == "nf4":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=getattr(torch, m["dtype"]),
        )

    # A fixed batch size and no CPU offload make performance easier to interpret.
    class StrictHFLM(HFLM):
        def _loglikelihood_tokens(self, requests, *args, **kwargs):
            # Harness may otherwise left-truncate scoring requests even with truncation=False.
            # Fail visibly so an unnoticed prompt change cannot alter a benchmark.
            for _, context, continuation in requests:
                if len(context) + len(continuation) > self.max_length + 1:
                    raise ValueError(
                        "Scoring request exceeds max_length; increase it in a new run. "
                        "No results were silently truncated."
                    )
            return super()._loglikelihood_tokens(requests, *args, **kwargs)

    return StrictHFLM(
        pretrained=m["id"],
        revision=revision,
        device=m["device"],
        dtype=m["dtype"],
        batch_size=e["batch_size"],
        max_length=m["max_length"],
        truncation=False,
        trust_remote_code=False,
        **kwargs,
    )


@contextlib.contextmanager
def run_lock(out):
    lock = out / ".running.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"Run locked: {lock}. See docs/TROUBLESHOOTING.md") from exc
    os.write(fd, f"pid={os.getpid()}\n".encode())
    os.close(fd)
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def run(config, stage, out, resume=False):
    require_eval()
    from lm_eval import simple_evaluate
    from lm_eval.utils import handle_non_serializable

    from .report import summarize

    out = Path(out)
    if out.exists() and any(out.iterdir()) and not resume:
        raise ValueError("Run directory is not empty; use a new --out or --resume")
    out.mkdir(parents=True, exist_ok=True)
    with run_lock(out):
        manifest_path = out / "manifest.json"
        identity = fingerprint(config, stage)
        if resume:
            if not manifest_path.exists():
                raise ValueError("--resume needs an existing manifest.json")
            manifest = read_json(manifest_path)
            if manifest["fingerprint"] != identity:
                raise ValueError("Config/code/runtime/stage changed; start a new run directory")
        else:
            manifest = {
                "schema_version": 1,
                "created_at": now(),
                "fingerprint": identity,
                **plan(config, stage),
                "pins": resolve_pins(config),
                "environment": environment(),
                "completed": {},
            }
            write_json(manifest_path, manifest)
            write_effective_config(out / "effective-config.toml", config)
            repo_lock = Path(__file__).parents[2] / "uv.lock"
            if repo_lock.is_file():
                shutil.copy2(repo_lock, out / "uv.lock")
        log = logging.FileHandler(out / "run.log", encoding="utf-8")
        log.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logging.getLogger().addHandler(log)
        model = None
        try:
            for name in TASKS:
                if name in manifest["completed"]:
                    for relative, expected in manifest["completed"][name]["files"].items():
                        path = out / relative
                        if not path.is_file() or file_hash(path) != expected:
                            raise ValueError(f"Completed artifact missing/modified: {path}")
                    print(f"Skipping verified completed benchmark: {name}", flush=True)
                    continue
                if model is None:
                    model = make_model(config, manifest["pins"]["model"])
                    import torch

                    manifest["hardware"] = {
                        "cuda": torch.version.cuda,
                        "device": config["model"]["device"],
                        "gpu": torch.cuda.get_device_name(config["model"]["device"])
                        if config["model"]["device"].startswith("cuda")
                        else None,
                        "parameter_count": sum(p.numel() for p in model.model.parameters()),
                    }
                    write_json(manifest_path, manifest)
                print(f"Evaluating {name}, stage={stage} ...", flush=True)
                started = time.perf_counter()
                e = config["evaluation"]
                if config["model"]["device"].startswith("cuda"):
                    import torch

                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                results = simple_evaluate(
                    model=model,
                    tasks=task_configs(name, stage, manifest["pins"]),
                    num_fewshot=e["num_fewshot"],
                    limit=STAGES[stage],
                    apply_chat_template=e["apply_chat_template"],
                    fewshot_as_multiturn=False,
                    random_seed=e["seed"],
                    numpy_random_seed=e["seed"],
                    torch_random_seed=e["seed"],
                    fewshot_random_seed=e["seed"],
                    bootstrap_iters=0,
                    log_samples=True,
                )
                if results is None:
                    raise RuntimeError("Harness returned no results; use a single process")
                peak = None
                if config["model"]["device"].startswith("cuda"):
                    torch.cuda.synchronize()
                    peak = torch.cuda.max_memory_allocated() / 1024**3
                elapsed = time.perf_counter() - started
                samples = results.pop("samples")
                files = {}
                for task, examples in samples.items():
                    path = out / "samples" / f"{task}.jsonl"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temp = path.with_name(path.name + ".tmp")
                    with temp.open("w", encoding="utf-8") as f:
                        for example in examples:
                            f.write(canonical(example) + "\n")
                    temp.replace(path)
                    files[str(path.relative_to(out)).replace("\\", "/")] = file_hash(path)
                # Harness also contains e.g. torch dtypes; use its serializer for this boundary.
                import json

                results = json.loads(json.dumps(results, default=handle_non_serializable))
                result_path = out / f"{name}.json"
                write_json(result_path, results)
                files[result_path.name] = file_hash(result_path)
                manifest["completed"][name] = {
                    "finished_at": now(),
                    "seconds": elapsed,
                    "peak_allocated_gib": peak,
                    "files": files,
                }
                write_json(manifest_path, manifest)
            manifest["finished_at"] = now()
            write_json(manifest_path, manifest)
            return summarize(out)
        finally:
            logging.getLogger().removeHandler(log)
            log.close()
