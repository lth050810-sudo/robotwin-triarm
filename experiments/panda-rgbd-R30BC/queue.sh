#!/bin/bash
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"
job=$PWD
source /root/robotwin-runtime-20261024/env.sh
cd "$job"
worker() {
    local gpu=$1 i a status
    for ((i=gpu;i<28;i+=8)); do
        for a in 1 2 3; do
            CUDA_VISIBLE_DEVICES="$gpu" /root/robotwin-runtime-20261024/venv/bin/python -Bu collect.py "$i" "$a" >"collect-$i-$a.log" 2>&1
            status=$?
            if ((status!=0)); then echo "infrastructure error $i $a"; break; fi
            if python -c "import json,sys;sys.exit(not json.load(open('pair-%02d-a%d/verdict.json'%($i,$a)))['passed'])"; then break; fi
        done
    done
}
for gpu in {0..7}; do worker "$gpu" & done
wait
date -u > queue.complete
