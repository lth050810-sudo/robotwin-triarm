#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
py=../panda-dp-20261116-SayUOp/venv/bin/python
"$py" -B candidates.py capture rendered native
"$py" -B - <<'PY'
import json
from pathlib import Path
c=json.loads(Path("candidates.json").read_text())
native=c["native"]
exact=(native["original_physics"]==native["replay_physics"] and max(native["errors"].values())==0)
method="native" if exact else "rendered"
assert c[method]["original_decision_replica"]
Path("method.json").write_text(json.dumps({"method":method,"native_exact":exact},indent=2))
PY
"$py" -B diagnosis.py
"$py" -B summarize.py
"$py" -B sensitivity.py
"$py" -B right_view.py
"$py" -B pixel_figure.py
"$py" -B tables.py
"$py" -B package.py
sha256sum -c delivery.sha256

