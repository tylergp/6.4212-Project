#!/bin/bash
# Train one behavior-cloning policy on ORCD Engaging.
#
# Submit from the repository checkout on Engaging, e.g.
#     sbatch --export=ALL,DATASET_NAME=force_v1,POLICY_TYPE=flow_matching,RUN_NAME=force_flow_v1 learning/cluster/train_bc.slurm
#     sbatch --export=ALL,DATASET_NAME=base_v2,POLICY_TYPE=mlp,RUN_NAME=base_mlp_v2 learning/cluster/train_bc.slurm
#
# The stride (policy rate), epochs, observation history and features default
# by the dataset's task (force: 20 Hz, 70k gradient steps, 4-step history with
# the step-averaged wrench); set STRIDE / EPOCHS / OBS_HORIZON / EXTRA_ARGS to
# override. Training uses one GPU.
#
# TODO: set the partition (and GPU type if your partition names types).
#SBATCH --job-name=peg_in_hole_state_bc
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 02:00:00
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

DATASET="${DATASET:-$ENGAGING_DATA/${DATASET_NAME:-force_v1}}"
POLICY_TYPE="${POLICY_TYPE:-flow_matching}"   # mlp | flow_matching | diffusion
RUN_NAME="${RUN_NAME:-${POLICY_TYPE}_${SLURM_JOB_ID:-local}}"
SAVE_DIR="$ENGAGING_RUNS/$RUN_NAME"

echo "job ${SLURM_JOB_ID:-local} on $(hostname): $POLICY_TYPE -> $SAVE_DIR"
nvidia-smi || true

OPTIONAL=()
[[ -n "${STRIDE:-}" ]] && OPTIONAL+=(--stride "$STRIDE")
[[ -n "${EPOCHS:-}" ]] && OPTIONAL+=(--epochs "$EPOCHS")
[[ -n "${OBS_HORIZON:-}" ]] && OPTIONAL+=(--obs_horizon "$OBS_HORIZON")

uv run --no-sync python learning/train_policy.py \
    --dataset_path "$DATASET" \
    --policy_type "$POLICY_TYPE" \
    --pred_horizon "${PRED_HORIZON:-16}" \
    --action_horizon "${ACTION_HORIZON:-8}" \
    --batch_size "${BATCH_SIZE:-256}" \
    --keep_top_k "${KEEP_TOP_K:-3}" \
    --seed "${SEED:-0}" \
    --save_dir "$SAVE_DIR" \
    "${OPTIONAL[@]}" \
    ${EXTRA_ARGS:-}
