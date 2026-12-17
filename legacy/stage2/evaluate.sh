#!/usr/bin/env bash
# Evaluate four new adapters, a common parent at three budgets, and the base model.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3
export XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/hf" TORCH_HOME="$PWD/cache/torch" TMPDIR="$PWD/tmp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out=${1:-stage2}
sha256sum -c stage2/frozen.sha256
hold() {
    local dest=$1 budget=$2
    shift 2
    python -c 'import torch, infer
torch.cuda.set_per_process_memory_fraction(0.28)
infer.main()' --data stage2/data/holdout.jsonl --images stage2/data/images --modes grounded --batch 16 \
    --budget "$budget" --out "$out/results/hold-$dest.jsonl" "$@"
}
worker() {
    export CUDA_VISIBLE_DEVICES=$1
    local name=w$2-s$3 budget=$4
    hold "$name" 384 --adapter "$out/runs/$name/adapter"
    if [[ "$budget" != base ]]; then
        hold "sft$budget" "$budget" --adapter runs/sft/adapter
    else
        hold base 384
    fi
}
pids=()
for job in '0 1 42 384' '1 16 42 224' '2 1 123 96' '3 16 123 base'; do
    read -r gpu weight seed budget <<< "$job"
    worker "$gpu" "$weight" "$seed" "$budget" > "$out/logs/eval-$gpu.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
