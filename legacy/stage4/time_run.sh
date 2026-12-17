#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/hf" TMPDIR="$PWD/tmp" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${1:?GPU}"
if [[ -n "${2:-}" ]]; then until test -s "$2"; do sleep 3; done; fi
sha256sum -c stage4/inputs.sha256 stage4/frozen.sha256
while (( $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits) < 43000 )); do sleep 5; done
python -u -m stage4.timing
