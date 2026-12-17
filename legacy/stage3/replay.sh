#!/usr/bin/env bash
# Launch a clean four-GPU reproduction without overwriting original artifacts.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
base="$PWD"
dest=${1:?Choose an unused output directory}
test ! -e "$dest" || { echo "Directory already exists" >&2; exit 1; }
sha256sum -c stage3/results/{protocol,training,probe,risk_freeze}.sha256
sha256sum -c stage2/results/adapters.sha256
for i in 0 1 2 3; do
    free=$(nvidia-smi -i "$i" --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free < 18000 )); then echo "Insufficient free memory for batch 16 on GPU $i" >&2; exit 1; fi
done
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
cd "$dest"
mkdir -p tmp cache stage3/{logs,runs,results}
for file in data stage2 models; do ln -s "$base/$file" "$file"; done
cp "$base"/*.py .
cp "$base"/stage3/{*.py,worker.sh,protocol.md} stage3/
cp -R "$base/stage3/tests" stage3/
ln -s "$base/stage3/data" stage3/data
cp "$base"/stage3/results/{risk_weights.json,protocol.sha256,risk_freeze.sha256} stage3/results/
export PATH="$base/.venv/bin:$PATH"
run() {
    local gpu=$1 logfile=$2
    shift 2
    bash stage3/worker.sh "$gpu" "$@" >"stage3/logs/$logfile.log" 2>&1 &
    pids+=("$!")
}
finish() {
    local e=0
    for pid in "${pids[@]}"; do wait "$pid" || e=1; done
    pids=()
    if ((e)); then echo "A worker failed, see stage3/logs" >&2; exit 1; fi
}
pids=()
run 0 parent42 free/parent-s42 probe/parent-s42
run 1 parent123 free/parent-s123 probe/parent-s123
run 2 grpo42 train/grpo-s42 free/grpo-s42
run 3 grpo123 train/grpo-s123 free/grpo-s123
finish
run 0 clean42 train/clean-s42 free/clean-s42 probe/clean-s42
run 1 clean123 train/clean-s123 free/clean-s123 probe/clean-s123
run 2 mixed42 train/mixed-s42 free/mixed-s42 probe/mixed-s42
run 3 mixed123 train/mixed-s123 free/mixed-s123 probe/mixed-s123
finish
run 0 grpo42probe probe/grpo-s42
run 1 grpo123probe probe/grpo-s123
finish
sha256sum stage3/runs/*/adapter/adapter_model.safetensors >stage3/results/adapters.sha256
python -m stage3.audit_training --require-weights
python -m stage3.metrics
python -m stage3.probe_metrics
python -m stage3.risk_transfer
python -m stage3.geometry
python -m stage3.gallery
echo "Replayed in $PWD"
