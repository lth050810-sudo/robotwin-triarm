#!/usr/bin/env bash
# Start after the three v2 collectors have been submitted on the simulation host.
set -eo pipefail
cd "$(dirname "$0")"
source /root/robotwin-runtime-20261024/env.sh
candidate=$(realpath ../panda-history-20261120-R2/candidate)
export PYTHONPATH="$candidate/src:$candidate/src/tests:$candidate/tools:$candidate/upstream"
learner=../panda-dp-20261116-SayUOp/venv/bin/python
for name in teach-0-36-v2 teach-16-43-v2 teach-16-44-v2; do
    until test -s "$name/result.json"; do sleep 10; done
done
"$learner" -B admit.py collection-runs.json
CUDA_VISIBLE_DEVICES=4 "$learner" -u -B train.py
lane() {
    local slot=$1
    shift
    for case_id in "$@"; do
        for variant in R10 R13; do
            python -B evaluate.py run "$variant" "$case_id" "$slot" || return 1
        done
    done
}
lane 0 2026112201 & a=$!
lane 1 2026112202 & b=$!
lane 2 2026112203 & c=$!
lane 3 2026112204 & d=$!
failed=0
for pid in "$a" "$b" "$c" "$d"; do wait "$pid" || failed=1; done
test "$failed" = 0
"$learner" -B score.py
(cd ../panda-handoff-R11 && sha256sum -c weights.before) > frozen-after.txt
