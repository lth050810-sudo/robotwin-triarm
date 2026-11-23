#!/bin/bash
# Resume missing attempts without replacing any original log or verdict.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"
job=$PWD
source /root/robotwin-runtime-20261024/env.sh
cd "$job"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for idx in "$@"; do
    gpu=$((idx%8))
    for attempt in 1 2 3; do
        folder=$(printf 'pair-%02d-a%d' "$idx" "$attempt")
        if [[ ! -d "$folder" ]]; then
            CUDA_VISIBLE_DEVICES=$gpu python -Bu collect.py "$idx" "$attempt" >"resume-$idx-$attempt.log" 2>&1
        fi
        [[ -f "$folder/verdict.json" ]] || break
        python -c "import json,sys;sys.exit(not json.load(open('$folder/verdict.json'))['passed'])" && break
    done
done
