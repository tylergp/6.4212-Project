#!/usr/bin/env bash
# Move datasets to Engaging and checkpoints back
#
#     bash learning/cluster/sync.sh push-data data/datasets/base_v1
#     bash learning/cluster/sync.sh pull-run flow_matching_123456
#     bash learning/cluster/sync.sh pull-runs        # every run directory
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
        rsync -avz --progress "$REMOTE:$ENGAGING_RUNS/$run" results/checkpoints/
        ;;
    pull-runs)
        mkdir -p results/checkpoints
        rsync -avz --progress "$REMOTE:$ENGAGING_RUNS/" results/checkpoints/
        ;;
    *)
        sed -n '2,10p' "$0"
        exit 1
        ;;
esac
