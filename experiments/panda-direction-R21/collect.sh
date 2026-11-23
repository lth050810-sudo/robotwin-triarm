#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
here="$PWD"
source /root/robotwin-runtime-20261024/env.sh
cd "$here"
pids=()
for trial in a b; do
  for suffix in 1 4 7 12; do
    slot=${#pids[@]}
    CUDA_VISIBLE_DEVICES="$slot" python -B collect.py horizontal "$suffix" "$trial" > "collect-$suffix-$trial.log" 2>&1 &
    pids+=("$!")
  done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$status" > collection-status.txt
