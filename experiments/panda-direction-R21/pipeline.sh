#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
dir="$PWD"
source /root/robotwin-runtime-20261024/env.sh
cd "$dir"
export PYTHONDONTWRITEBYTECODE=1
py=../panda-dp-20261116-SayUOp/venv/bin/python
"$py" -B admit.py
"$py" -B package.py
"$py" -B verify_pairs.py
bash run.sh
"$py" -B pair_scores.py
"$py" -B validation.py
"$py" -B score.py
"$py" -B finish.py
sha256sum -c delivery.sha256

