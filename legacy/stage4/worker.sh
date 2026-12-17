#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/hf" TMPDIR="$PWD/tmp" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${1:?GPU}"
seed=${2:?seed}
shift 2
mkdir -p stage4/{logs,results}
for job in "$@"; do
  task=${job%/*}
  split=${job#*/}
  while (( $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits) < 19000 )); do sleep 10; done
  echo "$(date -u) GPU $CUDA_VISIBLE_DEVICES starting $job $seed"
  case "$task" in
    crop) python -u -m stage4.crop "$seed" "$split" ;;
    base) python -u infer.py --data "stage4/data/$split.jsonl" --images stage4/data/images --adapter "stage2/runs/w1-s$seed/adapter" --budget 384 --batch 16 --modes grounded --out "stage4/results/base-$split-s$seed.jsonl" ;;
    high) python -u -m stage4.high "$seed" "$split" ;;
    *) exit 2 ;;
  esac
  echo "$(date -u) done $job $seed"
done
