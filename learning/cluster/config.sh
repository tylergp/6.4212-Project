# Shared settings for the ORCD Engaging scripts. Fill in the TODO values,
# then source this file (the other scripts do it for you).
#
# Find your scratch directory and GPU partitions on an Engaging login node:
#     ls -d /orcd/scratch/*/*/$USER /orcd/scratch/$USER 2>/dev/null
#     sinfo -o "%P %G %l" | grep -i gpu
# and check ORCD's documentation for which partitions your account may use.

# Your Kerberos username on Engaging.
ENGAGING_USER="${ENGAGING_USER:-proctort}"
# Login host used by rsync/ssh from your laptop.
ENGAGING_HOST="${ENGAGING_HOST:-orcd-login.mit.edu}"
# Fast storage for code, environment, datasets and checkpoints (not $HOME).
ENGAGING_SCRATCH="${ENGAGING_SCRATCH:-/orcd/scratch/orcd/013/proctort}"
# Repository checkout on Engaging.
ENGAGING_REPO="${ENGAGING_REPO:-$ENGAGING_SCRATCH/6.4212-Project}"
# Where datasets and checkpoints live on Engaging.
ENGAGING_DATA="${ENGAGING_DATA:-$ENGAGING_SCRATCH/bc_data}"
ENGAGING_RUNS="${ENGAGING_RUNS:-$ENGAGING_SCRATCH/bc_runs}"
# Simulation jobs (Drake in Apptainer): evaluation results, collected
# demonstrations, and the container image.
ENGAGING_EVAL="${ENGAGING_EVAL:-$ENGAGING_SCRATCH/bc_eval}"
ENGAGING_DEMOS="${ENGAGING_DEMOS:-$ENGAGING_SCRATCH/bc_demos}"
ENGAGING_SIF="${ENGAGING_SIF:-$ENGAGING_SCRATCH/containers/drake_sim.sif}"
# Unpacked image directory, used instead of the .sif when the login node
# cannot build squashfs images (see setup_sim_engaging.sh).
ENGAGING_SANDBOX="${ENGAGING_SANDBOX:-$ENGAGING_SCRATCH/containers/drake_sim_sandbox}"

check_config() {
    if [[ "$ENGAGING_USER$ENGAGING_SCRATCH" == *TODO* ]]; then
        echo "Edit learning/cluster/config.sh (or export ENGAGING_USER and" \
             "ENGAGING_SCRATCH) before running this script." >&2
        exit 1
    fi
}
