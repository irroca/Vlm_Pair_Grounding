#!/usr/bin/env bash
# Queue a probe only once its checkpoint is complete and the GPU has headroom.
set -euo pipefail
gpu=${1:?GPU index}
shift
for name in "$@"; do
    while true; do
        available=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        if (( available >= 18000 )) && [[ -f "stage3/runs/$name/train.json" || "$name" = parent-* ]]; then
            break
        fi
        sleep 12
    done
    bash stage3/worker.sh "$gpu" "probe/$name"
done
