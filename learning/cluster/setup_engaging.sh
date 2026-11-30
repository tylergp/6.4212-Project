#!/usr/bin/env bash
# One-time environment setup using uv.
# Run from the repository checkout on Engaging:
#     bash learning/cluster/setup_engaging.sh
# Installs only the training dependencies (PyTorch, diffusers, numpy) into
# .venv inside the checkout; Drake is not needed for training.
set -euo pipefail
cd "$(dirname "$0")/../.."
source learning/cluster/config.sh
check_config

if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv into ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# Keep uv's caches and managed Pythons off the small home quota.
export UV_CACHE_DIR="$ENGAGING_SCRATCH/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$ENGAGING_SCRATCH/.local/uv-python"
mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$ENGAGING_DATA" "$ENGAGING_RUNS" logs

uv python install 3.13
uv sync --only-group train

uv run --no-sync python - <<'EOF'
import torch
print("torch", torch.__version__, "CUDA build:", torch.version.cuda,
      "| GPU visible on this node:", torch.cuda.is_available())
EOF
echo "Environment ready in $(pwd)/.venv (GPUs are only visible inside GPU jobs)."
