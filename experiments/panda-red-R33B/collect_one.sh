#!/usr/bin/env bash
set -eu
job="$(cd "$(dirname "$0")" && pwd)"
source /root/robotwin-runtime-20261024/env.sh
cd "$job"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="$1"
exec python -Bu collect_run.py "$2" "$3" "$4" >"collect-$2-$3-a$4.log" 2>&1
