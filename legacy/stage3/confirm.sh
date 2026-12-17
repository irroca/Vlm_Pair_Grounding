#!/usr/bin/env bash
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/hf" TORCH_HOME="$PWD/cache/torch" TMPDIR="$PWD/tmp"
cd "$(dirname "$0")/.."
sha256sum -c stage3/results/adapters.sha256 stage3/confirm/frozen.sha256
gpu=${1:?GPU}
name=${2:?model}
while (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) < 18000 )); do sleep 10; done
CUDA_VISIBLE_DEVICES=$gpu python -u infer.py --data stage3/confirm/test.jsonl --images stage3/confirm/images --adapter "stage3/runs/$name/adapter" --modes grounded --batch 16 --budget 384 --out "stage3/confirm/free-$name.jsonl"
