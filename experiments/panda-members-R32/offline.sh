#!/usr/bin/env bash
set -eu
cd "$(dirname "$(readlink -f "$0")")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=7
py=../panda-dp-20261116-SayUOp/venv/bin/python
while true; do
    ready=$(python -c "import json,pathlib; print(sum(json.load(p.open())['passed'] for p in pathlib.Path('.').glob('*-a*/verdict.json')))")
    cached=$(python -c "import pathlib; print(len(list(pathlib.Path('cache').glob('*.npz'))))")
    if (( ready>cached )); then
        "$py" -Bu prepare.py
    fi
    if (( ready==35 )); then
        if [[ ! -s scores.json ]]; then
            "$py" -Bu ablate.py
        fi
        "$py" -Bu verify.py
        "$py" -Bu report.py
        sha256sum -c frozen.sha256
        break
    fi
    if [[ -f queue.complete ]] && python -c "from pathlib import Path; exit(any(not (p/'verdict.json').exists() for p in Path('.').glob('*-a4') if p.is_dir()))"; then
        echo "Collection ended with $ready of 35 admitted sources"
        exit 2
    fi
    sleep 50
done
