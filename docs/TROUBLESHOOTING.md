# Troubleshooting

## Model download returns 401 / 403 or a gated-repository error

Request access and accept the relevant terms on the [official model page](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct). Run `hf auth login` using the same approved account, then `llmbench doctor --check-access`. The token needs read permission; fine-grained token settings must permit access to the relevant gated repository. Keep tokens out of messages to your instructor and command screenshots.

## torch.cuda.is_available() is false

Check `nvidia-smi` and the driver, then confirm that you installed a CUDA wheel. Use the cuda setup profile in a fresh environment. Do not enable both cpu and cuda extras. The repository locks PyTorch 2.9.1 with CUDA 12.8; the driver must be compatible. A separately compiled CUDA toolkit is not required. Refer to the [official PyTorch installation guide](https://pytorch.org/get-started/locally/). The CPU profile requires `dtype=float32`.

## CUDA out of memory

Close other applications using GPU memory. The default batch size is already 1. Use the CPU profile, or install the quantization dependencies and use NF4. Changing precision requires a new output directory because it changes the experiment. Do not silently discard examples to get a run to finish. If context length causes memory pressure, inspect actual prompt lengths. Reducing the context limit can trigger an oversized-input error; report that condition rather than truncating benchmark questions.

## Scoring request exceeds max_length

The starter rejects silent truncation. Copy the configuration, increase `model.max_length` within the model's supported context window, and start a new run. The default 4096 tokens is generally sufficient for the zero-shot protocol, but different templates, versions, or extensions require verification.

## Downloads are slow or the network disconnects

Hugging Face caches model and dataset files for reuse. Set `HF_HOME` to change the cache location and ensure sufficient disk space. Keep the cache out of git. Offline mode fails if required files have not been cached. New runs still contact Hub APIs to resolve commits; resumed runs reuse their saved pins.

## Resume is rejected after environment or configuration changes

This check prevents mixing experimental settings within one result. Restore the original configuration, code, Python, and package versions, or choose a new directory. Adding or removing quant/dev extras through `uv sync` can change recorded package versions. Install planned extensions before formal runs when possible. Start a new run after moving to different hardware as well.

## Run locked

Normal exit and Ctrl+C clean up `.running.lock`. Forced termination or a restart may leave a stale lock. First verify that no evaluation process is writing to the directory, then remove only that directory's `.running.lock` file and resume with the original command plus `--resume`. Preserve the manifest and completed results.

## Windows blocks setup or activation scripts

Follow your device-management policy when allowing local scripts for the current PowerShell process. Alternatively, run the equivalent commands directly:

```powershell
uv sync --frozen --python 3.11 --extra eval --extra cuda --extra dev
.\.venv\Scripts\llmbench.exe plan
.\.venv\Scripts\hf.exe auth login
```

You can invoke `.venv\Scripts\llmbench.exe` directly without activating the environment. Hugging Face symlink warnings on Windows generally affect cache space rather than model scores.

## Scores differ from the model card

Check the exact model variant and commit, few-shot count, chat template, task version, split, precision, and metric. Model cards often use different protocols. Repeatedly choosing prompts on test data to match an expected number undermines evaluation; report the actual result under your fixed protocol.
