#!/bin/bash
# Train one behavior-cloning policy on ORCD Engaging.
#
# Submit from the repository checkout on Engaging, e.g.
#     sbatch learning/cluster/train_bc.slurm
#     sbatch --export=ALL,POLICY_TYPE=mlp,RUN_NAME=mlp_v1 learning/cluster/train_bc.slurm
#
# TODO: set the partition (and GPU type if your partition names types).
#SBATCH --job-name=peg_in_hole_state_bc
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:2
#SBATCH -t 06:00:00
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -o /home/%u/__/logs/train_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source learning/cluster/config.sh
check_config
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$ENGAGING_SCRATCH/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$ENGAGING_SCRATCH/.local/uv-python"

DATASET="${DATASET:-$ENGAGING_DATA/base_v1}"
POLICY_TYPE="${POLICY_TYPE:-flow_matching}"   # mlp | flow_matching | diffusion
RUN_NAME="${RUN_NAME:-${POLICY_TYPE}_${SLURM_JOB_ID:-local}}"
SAVE_DIR="$ENGAGING_RUNS/$RUN_NAME"

echo "job ${SLURM_JOB_ID:-local} on $(hostname): $POLICY_TYPE -> $SAVE_DIR"
nvidia-smi || true

uv run --no-sync python learning/train_policy.py \
    --dataset_path "$DATASET" \
    --policy_type "$POLICY_TYPE" \
    --stride "${STRIDE:-5}" \
    --obs_horizon "${OBS_HORIZON:-2}" \
    --pred_horizon "${PRED_HORIZON:-16}" \
    --action_horizon "${ACTION_HORIZON:-8}" \
    --batch_size "${BATCH_SIZE:-256}" \
    --epochs "${EPOCHS:-300}" \
    --seed "${SEED:-0}" \
    --save_dir "$SAVE_DIR" \
    ${EXTRA_ARGS:-}
