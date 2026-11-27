#!/usr/bin/env bash
# Independent late queue entries use the same per-source lock and three-attempt ceiling.
set -eu
cd "$(dirname "$(readlink -f "$0")")"
job=$PWD
source /root/robotwin-runtime-20261024/env.sh
cd "$job"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for idx in 21 22 23 24 25 26 27; do
    (
        name=$(printf 'blue-%02d' "$idx")
        for a in 1 2 3; do
            CUDA_VISIBLE_DEVICES=$((idx%8)) python -Bu collect.py "$idx" "$a" >"backfill-$idx-$a.log" 2>&1 || true
            if python -c "import json,glob;exit(not any(json.load(open(p))['passed'] for p in glob.glob('$name-a*/verdict.json')))"; then break; fi
        done
    ) &
done
wait
