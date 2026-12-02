#!/usr/bin/env bash
# One-time setup for running the Drake simulation on Engaging (checkpoint
# selection, evaluation, demonstration/DAgger collection). Run on a login
# node from the repository checkout, after setup_engaging.sh:
#     bash learning/cluster/setup_sim_engaging.sh
#
# 1. Builds the Apptainer image learning/cluster/drake_sim.def (Debian 12,
#    glibc 2.36, Python 3.13) into $ENGAGING_SCRATCH/containers/ (a .sif
#    file, or a sandbox directory if the .sif cannot be built).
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

# mksquashfs starts one thread per CPU by default. Login nodes cap the number
# of threads/processes per user, which makes it fail with "Failed to create
# thread", so limit it (override with SQUASH_PROCS=...). If a .sif still cannot
# be built, fall back to an unpacked sandbox directory, which needs no squashfs.
SQUASH_PROCS="${SQUASH_PROCS:-4}"
SQUASH_ARGS=()
if "$APPTAINER" build --help 2>&1 | grep -q -- '--mksquashfs-args'; then
    SQUASH_ARGS=(--mksquashfs-args "-processors $SQUASH_PROCS")
fi
try_build() {  # try_build <output> <source> <build options...>
    local out="$1" src="$2"; shift 2
    rm -rf "$out"
    echo ">> $APPTAINER build $* $out $src"
    "$APPTAINER" build "$@" "$out" "$src" && return 0
    rm -rf "$out"
    return 1
}
DEF=learning/cluster/drake_sim.def
# Images built before drake_sim.def linked /usr/bin/python3 make Drake's
# model download fail ("sh: 1: /usr/bin/python3: not found"); rebuild those.
if [[ -f "$ENGAGING_SIF" || -d "$ENGAGING_SANDBOX" ]]; then
    sim_image
    if ! "$APPTAINER" exec "$SIM_IMAGE" test -e /usr/bin/python3; then
        echo "$SIM_IMAGE has no /usr/bin/python3 (needed by Drake's downloader); rebuilding it."
        rm -rf "$ENGAGING_SIF" "$ENGAGING_SANDBOX"
    fi
fi
FULL_IMAGE=docker://python:3.13-bookworm
if [[ ! -f "$ENGAGING_SIF" && ! -d "$ENGAGING_SANDBOX" ]]; then
    echo "Building the simulation image (a few minutes)"
    try_build "$ENGAGING_SIF" "$DEF" --fakeroot ${SQUASH_ARGS[@]+"${SQUASH_ARGS[@]}"} ||
    { echo "Could not build a .sif from $DEF; trying a sandbox directory."
      try_build "$ENGAGING_SANDBOX" "$DEF" --fakeroot --sandbox; } ||
    { echo "Fakeroot builds failed; trying the full python:3.13-bookworm image (no %post needed)."
      try_build "$ENGAGING_SIF" "$FULL_IMAGE" ${SQUASH_ARGS[@]+"${SQUASH_ARGS[@]}"} ||
      try_build "$ENGAGING_SANDBOX" "$FULL_IMAGE" --sandbox; } ||
    { echo "All image builds failed. See learning/cluster/README.md (Simulation jobs)." >&2; exit 1; }
fi
sim_image
echo "Using simulation image $SIM_IMAGE"
"$APPTAINER" exec "$SIM_IMAGE" test -e /usr/bin/python3 ||
    echo "WARNING: $SIM_IMAGE has no /usr/bin/python3; Drake cannot download drake_models." >&2

echo "Installing the project into $SIM_VENV"
"$APPTAINER" exec --bind "$ENGAGING_SCRATCH" "$SIM_IMAGE" \
    env UV_CACHE_DIR="$ENGAGING_SCRATCH/.cache/uv" UV_PROJECT_ENVIRONMENT="$SIM_VENV" \
        UV_PYTHON_DOWNLOADS=never \
    "$(command -v uv)" sync --frozen --group train --group eval --python /usr/local/bin/python3.13

# Building the environments also downloads Drake's model package once into
# $ENGAGING_SCRATCH/.cache/drake on the login node, so jobs on compute nodes find it cached
# instead of each worker downloading it.
sim_python - <<'PY'
import pydrake, torch
from controllers.force_task import ForceTaskEnv
from controllers.alignment_task import AlignmentTaskEnv
env = ForceTaskEnv()
AlignmentTaskEnv()
print("pydrake OK; force task env built; torch", torch.__version__,
      "| CUDA build", torch.version.cuda, "| GPU visible here:", torch.cuda.is_available())
PY
echo "Simulation environment ready (GPUs are only visible inside GPU jobs)."
