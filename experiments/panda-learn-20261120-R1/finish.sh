set -eu
cd "$(dirname "$0")"
D=../panda-dp-20261116-SayUOp/venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
while ! test -f lr1-raw10b/retest/result.json; do sleep 30; done
"$D" -B stages.py > baseline-stages.log
python3 -B compare.py
"$D" -B fit.py > fit.log
python3 -B run.py trained > trained.log
"$D" -B stages.py > final-stages.log
python3 -B compare.py
sha256sum -c hybrid.sha256 > freeze-after.log
sha256sum candidate/qpos.pt trained.pt ../dp20-hold-MlmncE/candidate/qpos.pt > weights.sha256
tar -czf results.tar.gz *.py finish.sh stages.json comparison.json fit.json coverage.json audit.json *stages.log *.sha256 freeze-after.log raw.log trained.log lr1-*/evaluate.py lr1-*/heads.jsonl lr1-*/retest/result.json lr1-*/retest/binding.json lr1-*/retest/contact-events.json
sha256sum results.tar.gz > results.sha256

