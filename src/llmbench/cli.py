"""Single student entry point: plan -> doctor -> chat -> benchmark -> report -> package."""

import argparse
import importlib.metadata
import json
import logging
import sys
import time
from pathlib import Path

from .core import STAGES, environment, load_config, plan, write_json


def doctor(config, check_access=False):
    from .runner import require_eval

    result = {"environment": environment(), "config": config, "issues": []}
    try:
        require_eval()
        import torch

        result["cuda_available"] = torch.cuda.is_available()
        if config["model"]["device"].startswith("cuda"):
            if not torch.cuda.is_available():
                result["issues"].append("CUDA not available; install a matching CUDA PyTorch wheel")
            else:
                device = torch.device(config["model"]["device"])
                free, total = torch.cuda.mem_get_info(device)
                result["gpu"] = {
                    "name": torch.cuda.get_device_name(device),
                    "free_gib": free / 1024**3,
                    "total_gib": total / 1024**3,
                }
        if config["model"]["quantization"] == "nf4":
            importlib.metadata.version("bitsandbytes")
        from huggingface_hub import get_token, hf_hub_download

        result["hf_token_present"] = bool(get_token())
        if check_access:
            # Downloads only the small config file. Never prints the credential.
            hf_hub_download(
                config["model"]["id"], "config.json", revision=config["model"]["revision"]
            )
            result["model_access"] = "ok"
    except Exception as exc:
        result["issues"].append(str(exc))
    result["ok"] = not result["issues"]
    return result


def chat(config, prompt, output=None):
    from .runner import make_model, require_eval

    require_eval()
    import torch
    from huggingface_hub import HfApi

    m = config["model"]
    revision = HfApi().model_info(m["id"], revision=m["revision"]).sha
    wrapped = make_model(config, revision)
    tokenizer, model = wrapped.tokenizer, wrapped.model
    # Inference demo always uses the model's chat format, independent of evaluation ablations.
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    n = inputs["input_ids"].shape[-1]
    if n + 128 > m["max_length"]:
        raise ValueError("Prompt too long for the configured context plus 128 output tokens")
    if m["device"].startswith("cuda"):
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **inputs, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )
    if m["device"].startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    tokens = generated[0, n:]
    result = {
        "model": m["id"],
        "revision": revision,
        "prompt": prompt,
        "response": tokenizer.decode(tokens, skip_special_tokens=True),
        "new_tokens": len(tokens),
        "generation_seconds": elapsed,
        "tokens_per_second": len(tokens) / elapsed,
        "note": "Generation demo; not a benchmark score. Model load time excluded.",
    }
    if output:
        write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Local small-LLM student benchmark starter")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "doctor", "chat", "benchmark"):
        p = sub.add_parser(command)
        p.add_argument("--config", default="configs/llama-1b.toml")
        if command in ("plan", "benchmark"):
            p.add_argument("--stage", choices=STAGES, default="smoke")
        if command == "doctor":
            p.add_argument("--check-access", action="store_true")
        if command == "chat":
            p.add_argument(
                "--prompt", default="Explain in three sentences what a language model does."
            )
            p.add_argument("--out", type=Path)
        if command == "benchmark":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--resume", action="store_true")
    for command in ("summarize", "errors", "package"):
        p = sub.add_parser(command)
        p.add_argument("run", type=Path)
        if command == "errors":
            p.add_argument("--limit", type=int, default=30)
        if command == "package":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--deployment", type=Path)
    p = sub.add_parser("compare")
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.command in ("plan", "doctor", "chat", "benchmark"):
            config = load_config(args.config)
        if args.command == "plan":
            result = plan(config, args.stage)
        elif args.command == "doctor":
            result = doctor(config, args.check_access)
        elif args.command == "chat":
            result = chat(config, args.prompt, args.out)
        elif args.command == "benchmark":
            from .runner import run

            result = run(config, args.stage, args.out, args.resume)
        else:
            from .report import compare, extract_errors, package_run, summarize

            if args.command == "summarize":
                result = summarize(args.run)
            elif args.command == "errors":
                if args.limit < 1:
                    raise ValueError("--limit must be positive")
                result = extract_errors(args.run, args.limit)
            elif args.command == "package":
                result = package_run(args.run, args.out, args.deployment)
            else:
                result = compare(args.left, args.right, args.out)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        if args.command == "doctor" and not result["ok"]:
            sys.exit(1)
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        parser.exit(1, f"Error: {exc}\nSee docs/TROUBLESHOOTING.md\n")
