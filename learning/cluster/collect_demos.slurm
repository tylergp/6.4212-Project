#!/bin/bash
# Demonstration or DAgger collection (learning/collect_demos.py) on Engaging.
# Episodes go to $ENGAGING_SCRATCH/bc_demos/<TASK>_demos/run_*; fetch them
# with `sync.sh pull-demos <TASK>` and build the dataset on the laptop as usual.
#
#     sbatch --export=ALL,TASK=force,EPISODES=200,SEED=24000,\
#     DAGGER_POLICY=force_flow_v3/policy_selected_ens.pt,ENSEMBLE=1 learning/cluster/collect_demos.slurm
#
# Variables: TASK, EPISODES, SEED (required; never reuse a seed), DAGGER_POLICY
# (PATH relative to $ENGAGING_RUNS unless absolute), BETA, ENSEMBLE=1,
# ACTION_HORIZON, NOISE_MM / NOISE_DEG (noise injection), WORKERS (default 20).
#SBATCH --job-name=bc_collect
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 03:00:00
#SBATCH -c 24
#SBATCH --mem=96G
#SBATCH -o /home/%u/__/logs/collect_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source learning/cluster/config.sh
check_config
source learning/cluster/sim_env.sh
find_apptainer

TASK="${TASK:?set TASK}"
ARGS=(--task "$TASK" --episodes "${EPISODES:?set EPISODES}" --seed "${SEED:?set SEED}"
      --workers "${WORKERS:-20}" --output "$ENGAGING_DEMOS/${TASK}_demos")
if [[ -n "${DAGGER_POLICY:-}" ]]; then
    path="$DAGGER_POLICY"; [[ "$path" == /* ]] || path="$ENGAGING_RUNS/$path"
    ARGS+=(--dagger-policy "$path")
fi
[[ -n "${BETA:-}" ]] && ARGS+=(--beta "$BETA")
[[ "${ENSEMBLE:-0}" == 1 ]] && ARGS+=(--temporal-ensemble)
[[ -n "${ACTION_HORIZON:-}" ]] && ARGS+=(--action-horizon "$ACTION_HORIZON")
[[ -n "${NOISE_MM:-}" ]] && ARGS+=(--noise-mm "$NOISE_MM")
[[ -n "${NOISE_DEG:-}" ]] && ARGS+=(--noise-deg "$NOISE_DEG")

mkdir -p "$ENGAGING_DEMOS"
echo "job ${SLURM_JOB_ID:-local} on $(hostname): collect_demos ${ARGS[*]}"
sim_python learning/collect_demos.py "${ARGS[@]}"
