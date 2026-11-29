#!/bin/bash
set -eu
cd "$(dirname "$(readlink -f "$0")")"
while [[ ! -f queue.complete ]]; do sleep 15; done
[[ "$(cat queue.complete)" == "0" ]]
py=../panda-dp-20261116-SayUOp/venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -Bu score_loop.py
"$py" -Bu physical.py
(cd ../panda-public-R33A-TF && sha256sum -c artifacts.sha256) > frozen-after.log
(cd ../panda-red-timing-R33B2 && sha256sum -c delivery.sha256) > timing-after.log
(cd ../panda-red-R33B && sha256sum weights/group2/*.pt) > group2-after.sha256
cmp frozen-before.log frozen-after.log
cmp timing-before.log timing-after.log
cmp group2-before.sha256 group2-after.sha256
sha256sum -c protocol.sha256
echo complete > scoring.complete
