#!/bin/bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
job=$PWD
source /root/robotwin-runtime-20261024/env.sh
cd "$job"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=../panda-dp-20261116-SayUOp/venv/bin/python
"$py" -c 'import json; assert json.load(open("evaluation.json"))["passed"]'
pids=()
for slot in 0 1 2 3; do
    seed=$((2026112201+slot))
    "$py" -Bu rollout.py run R31 "$seed" "$slot" >"launch-$seed.log" 2>&1 &
    pids+=("$!")
    sleep 5
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$status" >queue.complete
