#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3
export XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/hf" TORCH_HOME="$PWD/cache/torch" TMPDIR="$PWD/tmp"
out=${1:-stage2}
mkdir -p "$out"/{runs,results,logs}
worker() {
    export CUDA_VISIBLE_DEVICES=$1
    name=w$2-s$3
    python -u -m stage2.train_sft --out "$out/runs/$name" --weight "$2" --seed "$3"
    cp "$out/runs/$name/train.json" "$out/results/train-$name.json"
    python infer.py --adapter "$out/runs/$name/adapter" --out "$out/results/dev-$name.jsonl" --modes grounded --batch 16
}
pids=()
for job in '0 1 42' '1 16 42' '2 1 123' '3 16 123'; do
    read -r gpu weight seed <<< "$job"
    worker "$gpu" "$weight" "$seed" > "$out/logs/w$weight-s$seed.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
