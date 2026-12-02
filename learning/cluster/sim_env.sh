# Helpers for running the Drake simulation inside the Apptainer image on
# Engaging. Sourced by setup_sim_engaging.sh and the *.slurm simulation jobs,
# after config.sh, from the repository root.

SIM_VENV="$(pwd)/.venv-sim"

find_apptainer() {
    if ! command -v apptainer >/dev/null 2>&1 && ! command -v singularity >/dev/null 2>&1; then
        type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1 || true
        module load apptainer >/dev/null 2>&1 || true
    fi
    APPTAINER="$(command -v apptainer || command -v singularity || true)"
    if [[ -z "$APPTAINER" ]]; then
        echo "Apptainer not found. Check 'module avail apptainer' on Engaging." >&2
        exit 1
    fi
}

# Run the project's Python (Drake + PyTorch) inside the image, with the GPU.
# Picks the image built by setup_sim_engaging.sh: the .sif file, or the
# sandbox directory when the .sif could not be built.
sim_image() {
    if [[ -f "$ENGAGING_SIF" ]]; then
        SIM_IMAGE="$ENGAGING_SIF"
    elif [[ -d "$ENGAGING_SANDBOX" ]]; then
        SIM_IMAGE="$ENGAGING_SANDBOX"
    else
        echo "No simulation image at $ENGAGING_SIF or $ENGAGING_SANDBOX." \
             "Run learning/cluster/setup_sim_engaging.sh first." >&2
        return 1
    fi
}
sim_python() {
    sim_image || return 1
    "$APPTAINER" exec --nv --bind "$ENGAGING_SCRATCH" "$SIM_IMAGE" \
        env XDG_CACHE_HOME="$ENGAGING_SCRATCH/.cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
            PYTHONUNBUFFERED=1 MPLBACKEND=Agg \
        "$SIM_VENV/bin/python" "$@"
}

# NAME=PATH policy specs; PATH relative to $ENGAGING_RUNS unless absolute.
policy_args() {
    local spec name path
    for spec in $1; do
        name="${spec%%=*}"
        path="${spec#*=}"
        [[ "$path" == /* ]] || path="$ENGAGING_RUNS/$path"
        printf -- '--policy\n%s=%s\n' "$name" "$path"
    done
}
