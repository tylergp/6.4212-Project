#!/bin/bash
# Rollout-based checkpoint selection (evaluation/select_checkpoint.py) on
# Engaging: Drake runs in the Apptainer image on CPU workers, policies run on
# one L40S. Results are written into the run directory in $ENGAGING_RUNS,
# exactly as on the laptop (selection_<TAG>.json/.csv, policy_selected_<TAG>.pt).
#
#     sbatch --export=ALL,RUN_NAME=force_flow_v4,ENSEMBLE=1,TAG=ens learning/cluster/select_checkpoint.slurm
#
# Variables: RUN_NAME (required), TAG, ENSEMBLE=1 (temporal ensembling),
# ENSEMBLE_DECAY, ACTION_HORIZON, INFERENCE_STEPS, TIMEOUT (seconds;
# diagnostic only), TRIALS (config names in evaluation/configs, default: the
# task's validation set), LIMIT, SEED, WORKERS (default 20).
#SBATCH --job-name=bc_select
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 02:00:00
#SBATCH -c 24
#SBATCH --mem=96G
#SBATCH -o /home/%u/__/logs/select_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source learning/cluster/config.sh
check_config
source learning/cluster/sim_env.sh
find_apptainer

RUN_NAME="${RUN_NAME:?set RUN_NAME, e.g. force_flow_v4}"
ARGS=(--workers "${WORKERS:-20}")
[[ -n "${TAG:-}" ]] && ARGS+=(--tag "$TAG")
[[ "${ENSEMBLE:-0}" == 1 ]] && ARGS+=(--temporal-ensemble)
[[ -n "${ENSEMBLE_DECAY:-}" ]] && ARGS+=(--ensemble-decay "$ENSEMBLE_DECAY")
[[ -n "${ACTION_HORIZON:-}" ]] && ARGS+=(--action-horizon "$ACTION_HORIZON")
[[ -n "${INFERENCE_STEPS:-}" ]] && ARGS+=(--inference-steps "$INFERENCE_STEPS")
[[ -n "${TIMEOUT:-}" ]] && ARGS+=(--timeout "$TIMEOUT")
[[ -n "${LIMIT:-}" ]] && ARGS+=(--limit "$LIMIT")
[[ -n "${SEED:-}" ]] && ARGS+=(--seed "$SEED")
if [[ -n "${TRIALS:-}" ]]; then
    ARGS+=(--trials)
    for name in $TRIALS; do ARGS+=("evaluation/configs/$name.json"); done
fi

echo "job ${SLURM_JOB_ID:-local} on $(hostname): select $RUN_NAME ${ARGS[*]}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
sim_python evaluation/select_checkpoint.py "$ENGAGING_RUNS/$RUN_NAME" "${ARGS[@]}"
