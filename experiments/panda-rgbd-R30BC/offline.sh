#!/bin/bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
py=../panda-dp-20261116-SayUOp/venv/bin/python
sha256sum -c inputs.sha256
"$py" -Bu prepare.py
"$py" -Bu study.py
sha256sum results.json > repeat.sha256
"$py" -Bu study.py
sha256sum -c repeat.sha256
"$py" -Bu verify.py | tee verification.json
"$py" -Bu pack.py
sha256sum -c inputs.sha256
date -u >offline.complete
