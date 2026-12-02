#!/bin/bash
# Paired evaluation (evaluation/run_trials.py, then analyze.py) on Engaging:
# Drake runs in the Apptainer image on CPU workers, policies on one L40S.
# Writes $ENGAGING_SCRATCH/bc_eval/<OUT_NAME>.csv/.json, <OUT_NAME>_analysis.json
# and violin plots; fetch them with `sync.sh pull-eval <OUT_NAME>`.
#
#     sbatch --export=ALL,TASK=force,OUT_NAME=force_v4,ENSEMBLE=1,\
#     TRIALS="force_in_distribution force_out_of_distribution force_reference",\
#     POLICIES="flow=force_flow_v4/policy_selected_ens.pt dp=force_dp_v4/policy_selected_ens.pt" \
#         learning/cluster/run_trials.slurm
#
# Variables: TASK (force | alignment | base), OUT_NAME, TRIALS (config names
# in evaluation/configs), POLICIES (space-separated NAME=PATH, PATH relative to
# $ENGAGING_RUNS unless absolute), NO_CLASSICAL=1, CONTACT_METHOD, ENSEMBLE=1,
# ENSEMBLE_DECAY, ACTION_HORIZON, INFERENCE_STEPS, TIMEOUT (seconds;
# diagnostic only), LIMIT, SEED, WORKERS (default 16).
#SBATCH --job-name=bc_eval
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 04:00:00
#SBATCH -c 24
#SBATCH --mem=128G
#SBATCH -o /home/%u/__/logs/eval_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source learning/cluster/config.sh
check_config
source learning/cluster/sim_env.sh
find_apptainer

TASK="${TASK:?set TASK (force, alignment or base)}"
OUT_NAME="${OUT_NAME:?set OUT_NAME, e.g. force_v4}"
TRIALS="${TRIALS:?set TRIALS, e.g. \"force_in_distribution force_out_of_distribution\"}"
ARGS=(--task "$TASK" --workers "${WORKERS:-16}" --output "$ENGAGING_EVAL/$OUT_NAME.csv")
ARGS+=(--trials)
for name in $TRIALS; do ARGS+=("evaluation/configs/$name.json"); done
if [[ -n "${POLICIES:-}" ]]; then
    while IFS= read -r line; do ARGS+=("$line"); done < <(policy_args "$POLICIES")
fi
[[ "${NO_CLASSICAL:-0}" == 1 ]] && ARGS+=(--no-classical)
[[ -n "${CONTACT_METHOD:-}" ]] && ARGS+=(--contact-method "$CONTACT_METHOD")
[[ "${ENSEMBLE:-0}" == 1 ]] && ARGS+=(--temporal-ensemble)
[[ -n "${ENSEMBLE_DECAY:-}" ]] && ARGS+=(--ensemble-decay "$ENSEMBLE_DECAY")
[[ -n "${ACTION_HORIZON:-}" ]] && ARGS+=(--action-horizon "$ACTION_HORIZON")
[[ -n "${INFERENCE_STEPS:-}" ]] && ARGS+=(--inference-steps "$INFERENCE_STEPS")
[[ -n "${TIMEOUT:-}" ]] && ARGS+=(--timeout "$TIMEOUT")
[[ -n "${LIMIT:-}" ]] && ARGS+=(--limit "$LIMIT")
[[ -n "${SEED:-}" ]] && ARGS+=(--seed "$SEED")

mkdir -p "$ENGAGING_EVAL"
echo "job ${SLURM_JOB_ID:-local} on $(hostname): run_trials ${ARGS[*]}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
sim_python evaluation/run_trials.py "${ARGS[@]}"
sim_python evaluation/analyze.py "$ENGAGING_EVAL/$OUT_NAME.csv"
