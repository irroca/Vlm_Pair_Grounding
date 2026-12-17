#!/usr/bin/env bash
# One GPU for single-request timing. The other three process development interventions.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3
export XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/hf" TORCH_HOME="$PWD/cache/torch" TMPDIR="$PWD/tmp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out=${1:-stage2}
worker() {
    export CUDA_VISIBLE_DEVICES=$1
    local last=$2
    shift 2
    # Optionally start workers as their own GPU finishes its two inference jobs.
    if [[ -n "${EVAL_PARENT_PID:-}" ]]; then
        until [[ -s "$out/results/hold-$last.stats.json" ]]; do
            kill -0 "$EVAL_PARENT_PID" || return 1
            sleep 4
        done
        sleep 4
    fi
    [[ -s "$out/results/hold-$last.stats.json" ]] || return 1
    for model in "$@"; do
        if [[ "$model" == timing ]]; then
            python -u -m stage2.timing --out "$out/results/timing.json" > "$out/logs/timing.log" 2>&1
        else
            python -u -m stage2.intervene --work "$out" --run "$model" > "$out/logs/probe-$model.log" 2>&1
        fi
    done
}
pids=()
worker 2 sft96 timing & pids+=("$!")
worker 0 sft384 w1-s42 w1-s123 & pids+=("$!")
worker 1 sft224 w16-s42 w16-s123 & pids+=("$!")
worker 3 base sft & pids+=("$!")
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
