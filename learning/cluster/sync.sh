#!/usr/bin/env bash
# Move datasets to Engaging and checkpoints back
#
#     bash learning/cluster/sync.sh push-data data/datasets/base_v1
#     bash learning/cluster/sync.sh pull-run flow_matching_123456
#     bash learning/cluster/sync.sh pull-runs        # every run directory
#     bash learning/cluster/sync.sh list-runs        # what exists on Engaging
#     bash learning/cluster/sync.sh pull-eval force_v4  # evaluation CSV/plots -> results/eval/
#     bash learning/cluster/sync.sh list-evals
#     bash learning/cluster/sync.sh pull-demos force    # Engaging-collected runs -> data/force_demos/
#
# Code goes to Engaging through git (clone/pull the repository there), so
# only generated files are copied here. Checkpoints land in results/checkpoints/.
set -euo pipefail
cd "$(dirname "$0")/../.."
source learning/cluster/config.sh
check_config
REMOTE="$ENGAGING_USER@$ENGAGING_HOST"

case "${1:-}" in
    push-data)
        src="${2:?usage: sync.sh push-data <dataset directory>}"
        if [[ ! -f "${src%/}/dataset.npz" ]]; then
            echo "No ${src%/}/dataset.npz here. Run push-data on the computer that built" \
                 "the dataset (your laptop), from the repository root." >&2
            exit 1
        fi
        ssh "$REMOTE" "mkdir -p '$ENGAGING_DATA'"
        rsync -avz --progress "${src%/}" "$REMOTE:$ENGAGING_DATA/"
        ;;
    pull-run)
        run="${2:?usage: sync.sh pull-run <run name>}"
        mkdir -p results/checkpoints
        rsync -avz --progress "$REMOTE:$ENGAGING_RUNS/$run" results/checkpoints/ || {
            echo "Could not copy run '$run' from $ENGAGING_RUNS. Run names are the" \
                 "RUN_NAME given to sbatch (default <policy_type>_<jobid>); list them with:" \
                 "bash learning/cluster/sync.sh list-runs" >&2
            exit 1
        }
        ;;
    pull-runs)
        mkdir -p results/checkpoints
        rsync -avz --progress "$REMOTE:$ENGAGING_RUNS/" results/checkpoints/
        ;;
    list-runs)
        ssh "$REMOTE" "cd '$ENGAGING_RUNS' && for d in */; do
            printf '%-28s %s\n' \"\${d%/}\" \"\$(ls \"\$d\" | grep -c '\\.pt\$') checkpoints, \$(tail -n 1 \"\$d/train_log.csv\" 2>/dev/null | cut -d, -f1) epochs logged\";
        done"
        ;;
    pull-eval)
        name="${2:?usage: sync.sh pull-eval <OUT_NAME>}"
        mkdir -p results/eval
        rsync -avz --progress --include "${name}.*" --include "${name}_*" --exclude '*' \
            "$REMOTE:$ENGAGING_EVAL/" results/eval/
        ls results/eval/"${name}"* >/dev/null 2>&1 || {
            echo "No evaluation '$name' on Engaging; see: bash learning/cluster/sync.sh list-evals" >&2
            exit 1
        }
        ;;
    list-evals)
        ssh "$REMOTE" "cd '$ENGAGING_EVAL' 2>/dev/null && ls -1 *.csv 2>/dev/null | sed 's/\.csv\$//'"
        ;;
    pull-demos)
        task="${2:?usage: sync.sh pull-demos <task: force | alignment | base>}"
        mkdir -p "data/${task}_demos"
        rsync -avz --progress "$REMOTE:$ENGAGING_DEMOS/${task}_demos/" "data/${task}_demos/"
        ;;
    *)
        sed -n '2,15p' "$0"
        exit 1
        ;;
esac
