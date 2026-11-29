#!/usr/bin/env bash
set -eu
job="$(cd "$(dirname "$0")" && pwd)"
source /root/robotwin-runtime-20261024/env.sh
cd "$job"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for item in '0 2026111710 xy' '1 2026111712 xy' '2 2026111714 xy' '4 2026111710 height' '7 2026111712 height' '6 2026111714 height'; do
  read -r gpu seed kind <<< "$item"
  CUDA_VISIBLE_DEVICES="$gpu" python -Bu collect_run.py "$seed" "$kind" 1 >"collect-$seed-$kind-a1-early.log" 2>&1 &
  sleep 20
done
wait
