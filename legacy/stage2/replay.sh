#!/usr/bin/env bash
# Replay into a new directory with four visible L40s and an existing stage-one SFT.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=${1:?Specify a new directory such as stage2/runs/replay01}
mkdir -p "$(dirname "$out")"
mkdir "$out"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3
export XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/hf" TORCH_HOME="$PWD/cache/torch" TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
python -m stage2.check_inputs --data-only
sha256sum -c stage2/frozen.sha256
python -m unittest discover -s stage2/tests
bash stage2/fit.sh "$out"
sha256sum "$out"/runs/*/adapter/adapter_model.safetensors > "$out/results/adapters.sha256"
python -m stage2.metrics --phase dev --results "$out/results"
bash stage2/evaluate.sh "$out"
python -m stage2.metrics --phase hold --results "$out/results"
python -m stage2.cost --results "$out/results"
python -m stage2.cases --results "$out/results" --out "$out/results/cases.html"
bash stage2/diagnostics.sh "$out"
python -m stage2.intervene --work "$out"
