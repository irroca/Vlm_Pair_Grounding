#!/usr/bin/env bash
# From project root, with the project Python environment active.
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/hf" TORCH_HOME="$PWD/cache/torch" TMPDIR="$PWD/tmp"
export CUDA_VISIBLE_DEVICES="${1:?GPU}"
shift
mkdir -p stage3/{runs,logs,results}
for request in "$@"; do
  action=${request%/*}
  name=${request#*/}
  seed=${name##*-s}
  adapter="stage3/runs/$name/adapter"
  if [[ "$name" = parent-* ]]; then adapter="stage2/runs/w1-s$seed/adapter"; fi
  echo "starting $action $name on GPU $CUDA_VISIBLE_DEVICES"
  case "$action" in
    train) python -u -m stage3.train_direction --name "$name" ;;
    free) python -u infer.py --data stage3/data/test.jsonl --images stage3/data/images --adapter "$adapter" --budget 384 --batch 16 --modes grounded --out "stage3/results/free-$name.jsonl" ;;
    probe) python -u -m stage3.probe --name "$name" ;;
    *) exit 2 ;;
  esac
  echo "done $action $name"
done
