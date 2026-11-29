#!/usr/bin/env bash
set -eu
job="$(cd "$(dirname "$0")" && pwd)"
source /root/robotwin-runtime-20261024/env.sh
cd "$job"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
worker(){
  local gpu="$1" a="$2" pair seed kind
  shift 2
  for pair in "$@"; do
    seed=${pair%-*}
    kind=${pair##*-}
    CUDA_VISIBLE_DEVICES="$gpu" python -Bu collect_run.py "$seed" "$kind" "$a" >"collect-$pair-a$a.log" 2>&1 || true
  done
}
worker 0 1 0-xy 2026111710-xy &
worker 1 1 2026111701-xy 2026111712-xy &
worker 2 1 2026111704-xy 2026111714-xy &
worker 3 1 2026111707-xy &
worker 4 1 0-height 2026111710-height &
worker 5 1 2026111701-height 2026111712-height &
worker 6 1 2026111704-height 2026111714-height &
worker 7 1 2026111707-height &
wait
