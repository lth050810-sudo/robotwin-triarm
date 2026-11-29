#!/bin/bash
set -eu
cd "$(dirname "$(readlink -f "$0")")"
source /root/robotwin-runtime-20261024/env.sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python build_runner.py
pids=()
for slot in 0 1 2 3; do
  seed=$((2026112201+slot))
  ../panda-dp-20261116-SayUOp/venv/bin/python -Bu rollout.py run combined "$seed" "$slot" >"launch-$seed.log" 2>&1 &
  pids+=($!)
done
code=0
for p in "${pids[@]}"; do wait "$p" || code=1; done
echo "$code" > queue.complete
exit "$code"
