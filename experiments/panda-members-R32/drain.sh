#!/usr/bin/env bash
# Keep the late-queue workers occupied while full-trajectory retries finish.
set -eu
cd "$(dirname "$(readlink -f "$0")")"
job=$PWD
source /root/robotwin-runtime-20261024/env.sh
cd "$job"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for prior in 21 22 23 24 25 26 27; do
    (
        prev=$(printf 'blue-%02d' "$prior")
        passed() { python -c "import glob,json;exit(not any(json.load(open(p))['passed'] for p in glob.glob('$1-a*/verdict.json')))"; }
        while ! passed "$prev" && [[ ! -s "$prev-a3/verdict.json" ]]; do sleep 30; done
        start=$((prior-21))
        for idx in "$start" "$((start+7))" "$((start+14))"; do
            name=$(printf 'blue-%02d' "$idx")
            for a in 1 2 3; do
                if passed "$name"; then break; fi
                CUDA_VISIBLE_DEVICES=$((prior%8)) python -Bu collect.py "$idx" "$a" >"drain-$idx-$a.log" 2>&1 || true
            done
        done
    ) &
done
wait
