#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
device="${1:-cuda}"
if [[ "$device" != cuda && "$device" != cpu ]]; then
  echo "Usage: bash scripts/setup.sh [cuda|cpu]" >&2
  exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi
uv sync --frozen --python 3.11 --extra eval --extra "$device" --extra dev
echo "Ready. Activate: source .venv/bin/activate"
if [[ "$device" == cpu ]]; then
  echo "Then: llmbench doctor --config configs/llama-1b-cpu.toml"
else
  echo "Then: llmbench doctor"
fi
