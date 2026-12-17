#!/usr/bin/env bash
# Serial, single-GPU replay. Each command fails fast and keeps previous files.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
work=${1:?Pass a new output directory, e.g. runs/replay-01}
mkdir -p "$(dirname "$work")"
mkdir "$work"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3
export XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/hf" TORCH_HOME="$PWD/cache/torch"
export TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
python -m unittest discover -s tests
for rank in 0 1; do
  python infer.py --world 2 --rank "$rank" --batch 16 --out "$work/base$rank.jsonl"
done
cat "$work"/base{0,1}.jsonl > "$work/base.jsonl"
python gallery.py --input "$work/base.jsonl" --images data/images --output "$work/gallery.html"
python train.py --out "$work/sft" --count 128 --batch 4
python infer.py --adapter "$work/sft/adapter" --out "$work/sft.jsonl" --modes direct grounded --batch 16
for kind in answer joint consistent; do
  python train.py --kind "$kind" --init "$work/sft/adapter" --out "$work/$kind" \
    --start 128 --count 32 --batch 4 --group 4
  python infer.py --adapter "$work/$kind/adapter" --out "$work/$kind.jsonl" --modes grounded --batch 16
  cp "$work/$kind/rollouts.jsonl" "$work/rollouts-$kind.jsonl"
done
for kind in sft answer joint consistent; do
  cp "$work/$kind/train.json" "$work/train-$kind.json"
done
for kind in base sft joint; do
  adapter=()
  modes=(direct grounded)
  if [[ "$kind" != base ]]; then adapter=(--adapter "$work/$kind/adapter"); fi
  if [[ "$kind" == joint ]]; then modes=(grounded); fi
  python infer.py "${adapter[@]}" --out "$work/${kind}96.jsonl" --modes "${modes[@]}" --budget 96 --batch 16
  python cvbench.py "${adapter[@]}" --out "$work/cv-$kind.json"
  if [[ "$kind" != joint ]]; then
    python external.py "${adapter[@]}" --out "$work/blink-$kind.json"
  fi
done
python controls.py --ref "$work/cv-base.json" --out "$work/distance_controls.json"
python latency.py --out "$work/latency.json"
python analyze.py --out "$work/metrics.json" "$work"/{base,sft,answer,joint,consistent,base96,sft96,joint96}.jsonl
python infer.py --data data/heldout.jsonl --out "$work/heldout.jsonl" --modes direct grounded --batch 16
python analyze.py --data data/heldout.jsonl --out "$work/heldout_metrics.json" "$work/heldout.jsonl"
