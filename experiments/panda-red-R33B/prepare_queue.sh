#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export CUDA_VISIBLE_DEVICES=7 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=../panda-dp-20261116-SayUOp/venv/bin/python
while true; do
    admitted=$(python -c "from pathlib import Path; import json; print(sum(json.loads(p.read_text())['passed'] for p in Path('.').glob('red-*-a*/verdict.json') if p.stat().st_size))")
    cached=$(find cache -maxdepth 1 -name 'red-*.json' | wc -l)
    if (( admitted > cached )); then
        "$py" -Bu prepare.py new
    fi
    if (( admitted == 14 )); then
        "$py" -Bu prepare.py verify
        break
    fi
    sleep 25
done
