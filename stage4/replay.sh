#!/usr/bin/env bash
# Recompute new-image candidates and live timings from the frozen policies.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
base="$PWD"
dest=${1:?Choose a new replay directory}
test ! -e "$dest" || { echo "Destination exists" >&2; exit 1; }
sha256sum -c stage4/inputs.sha256 stage4/frozen.sha256 stage2/results/adapters.sha256
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
cd "$dest"
mkdir -p cache tmp stage4/{results,logs}
for src in .venv data models stage2 stage3; do ln -s "$base/$src" "$src"; done
cp "$base"/*.py .
cp "$base"/stage4/{*.py,*.sh,design.md,protocol.md,inputs.sha256,frozen.sha256} stage4/
cp -R "$base/stage4/tests" stage4/
ln -s "$base/stage4/data" stage4/data
cp "$base"/stage4/results/{crop-{fit,dev,hold}-s*.jsonl,policy.json,development.json} stage4/results/
source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
sha256sum -c stage4/inputs.sha256 stage4/frozen.sha256
python -m stage4.policy --check
if [[ "${2:-}" == --prepare-only ]]; then exit 0; fi
run_lanes() {
    local phase="$1" gpu seed failed=0
    local -a pids=()
    for gpu in 0 1 2 3; do
        seed=42; if (( gpu%2 )); then seed=123; fi
        (
        if [[ "$phase" == first ]]; then
            if ((gpu<2)); then
                bash stage4/worker.sh "$gpu" "$seed" high/test
            else
                bash stage4/worker.sh "$gpu" "$seed" base/test crop/test
            fi
        elif [[ "$phase" == second ]]; then
            if ((gpu<2)); then
                CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 python -m stage4.context "$seed" test
                bash stage4/worker.sh "$gpu" "$seed" high/confirm
            else
                bash stage4/worker.sh "$gpu" "$seed" base/confirm crop/confirm
            fi
        elif ((gpu<2)); then
            CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 python -m stage4.context "$seed" confirm
        fi
        ) >"stage4/logs/$phase-$gpu.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if ((failed)); then echo "See stage4/logs/$phase-*.log" >&2; exit 1; fi
}
run_lanes first
run_lanes second
run_lanes third
python -m stage4.metrics
python -m stage4.gallery
bash stage4/time_run.sh 3
python -m stage4.verify
