#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/hf" TMPDIR="$PWD/tmp" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${1:?GPU}"
seed=${2:?seed}
lane=${3:?base or high}
case "$lane" in
  base) prev=crop ;;
  high) prev=high ;;
  *) exit 2 ;;
esac
sha256sum -c stage4/inputs.sha256 stage4/frozen.sha256
until test -s "stage4/results/$prev-test-s$seed.stats.json"; do sleep 3; done
if [[ "$lane" = base ]]; then
  bash stage4/worker.sh "$1" "$seed" base/confirm crop/confirm
else
  python -u -m stage4.context "$seed" test
  bash stage4/worker.sh "$1" "$seed" high/confirm
  until test -s "stage4/results/base-confirm-s$seed.stats.json"; do sleep 3; done
  python -u -m stage4.context "$seed" confirm
fi
echo "finished $lane $seed"
