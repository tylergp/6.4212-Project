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
sim_python() {
    "$APPTAINER" exec --nv --bind "$ENGAGING_SCRATCH" "$ENGAGING_SIF" \
        env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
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
