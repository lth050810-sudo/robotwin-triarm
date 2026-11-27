#!/usr/bin/env bash
set -eu
cd "$(dirname "$(readlink -f "$0")")"
job=$PWD
source /root/robotwin-runtime-20261024/env.sh
cd "$job"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
worker() {
    local gpu=$1 i name a
    shift
    for i in "$@"; do
        name=$(python -c "import json; print(json.load(open('inventory.json'))[$i]['name'])")
        for a in 1 2 3; do
            if [[ ! -d "$name-a$a" ]]; then
                CUDA_VISIBLE_DEVICES=$gpu python -Bu collect.py "$i" "$a" >"$name-$a.log" 2>&1 || true
            fi
            if [[ -s "$name-a$a/verdict.json" ]] && python -c "import json; exit(not json.load(open('$name-a$a/verdict.json'))['passed'])"; then break; fi
        done
    done
}
worker 7 28 0 7 14 21 &
worker 1 29 1 8 15 22 &
worker 2 30 2 9 16 23 &
worker 3 31 3 10 17 24 &
worker 4 32 4 11 18 25 &
worker 5 33 5 12 19 26 &
worker 6 34 6 13 20 27 &
wait
date -u > queue.complete
