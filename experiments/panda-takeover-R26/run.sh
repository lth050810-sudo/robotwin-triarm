#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
here="$PWD"
base="$(dirname "$here")"
source /root/robotwin-runtime-20261024/env.sh
cd "$here"
export PYTHONDONTWRITEBYTECODE=1
python_bin="$base/panda-dp-20261116-SayUOp/venv/bin/python"
(cd "$base" && sha256sum -c "$here/frozen-before.sha256") > frozen-check.log
"$python_bin" -Bu admit.py
CUDA_VISIBLE_DEVICES=4 "$python_bin" -u train.py > train.log 2>&1
pids=()
for slot in 0 1 2 3; do
    seed=$((2026112201+slot))
    "$python_bin" -u evaluate.py run R26 "$seed" "$slot" > "launch-$seed.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
echo "$status" > rollout-status.txt
exit "$status"
