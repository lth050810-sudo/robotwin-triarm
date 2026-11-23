#!/bin/bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
job=$PWD
source /root/robotwin-runtime-20261024/env.sh
cd "$job"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=../panda-dp-20261116-SayUOp/venv/bin/python
pids=()
for slot in {0..7}; do
    version=R30
    if ((slot>=4)); then version=R26; fi
    seed=$((2026112201+slot%4))
    "$py" -Bu rollout.py run "$version" "$seed" "$slot" >"launch-$version-$seed.log" 2>&1 &
    pids+=("$!")
    sleep 5
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$status" >queue.complete
