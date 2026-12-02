#!/usr/bin/env bash
# One-time setup for running the Drake simulation on Engaging (checkpoint
# selection, evaluation, demonstration/DAgger collection). Run on a login
# node from the repository checkout, after setup_engaging.sh:
#     bash learning/cluster/setup_sim_engaging.sh
#
# 1. Builds the Apptainer image learning/cluster/drake_sim.def (Debian 12,
#    glibc 2.36, Python 3.13) into $ENGAGING_SCRATCH/containers/.
# 2. Inside it, installs the project with uv (Drake, manipulation, PyTorch,
#    eval tools) into .venv-sim, from the same uv.lock as your laptop.
# 3. Checks that pydrake, the force task and PyTorch import.
# The training environment (.venv) is not touched.
set -euo pipefail
cd "$(dirname "$0")/../.."
source learning/cluster/config.sh
check_config
source learning/cluster/sim_env.sh
find_apptainer
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || { echo "Run learning/cluster/setup_engaging.sh first (installs uv)." >&2; exit 1; }
export APPTAINER_CACHEDIR="$ENGAGING_SCRATCH/.cache/apptainer"
export APPTAINER_TMPDIR="$ENGAGING_SCRATCH/.cache/apptainer-tmp"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$(dirname "$ENGAGING_SIF")" \
    "$ENGAGING_EVAL" "$ENGAGING_DEMOS"

if [[ ! -f "$ENGAGING_SIF" ]]; then
    echo "Building $ENGAGING_SIF (a few minutes)"
    if ! "$APPTAINER" build --fakeroot "$ENGAGING_SIF" learning/cluster/drake_sim.def; then
        echo "Fakeroot builds are not available; using the full python:3.13-bookworm image."
        "$APPTAINER" build "$ENGAGING_SIF" docker://python:3.13-bookworm
    fi
fi

echo "Installing the project into $SIM_VENV"
"$APPTAINER" exec --bind "$ENGAGING_SCRATCH" "$ENGAGING_SIF" \
    env UV_CACHE_DIR="$ENGAGING_SCRATCH/.cache/uv" UV_PROJECT_ENVIRONMENT="$SIM_VENV" \
        UV_PYTHON_DOWNLOADS=never \
    "$(command -v uv)" sync --frozen --group train --group eval --python /usr/local/bin/python3.13

sim_python - <<'PY'
import pydrake, torch
from controllers.force_task import ForceTaskEnv
env = ForceTaskEnv()
print("pydrake OK; force task env built; torch", torch.__version__,
      "| CUDA build", torch.version.cuda, "| GPU visible here:", torch.cuda.is_available())
PY
echo "Simulation environment ready (GPUs are only visible inside GPU jobs)."
