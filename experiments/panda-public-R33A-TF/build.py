"""Derive an isolated launcher from the archived R32D harness with verified anchors."""
import ast
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent
assert all(json.loads((here / "results.json").read_text())["gate"].values())
source = (root / "panda-public-R33A/study.py").read_text()
feature, = [n for n in ast.parse(source).body if getattr(n, "name", None) == "feature"]
(here / "public_features.py").write_text("import numpy as np\n\n" + ast.get_source_segment(source, feature) + "\n")
weight = here / "weights/combined/all.pt"
(here / "deployment.json").write_text(json.dumps({"combined_sha256":hashlib.sha256(weight.read_bytes()).hexdigest()}))
s = (root/"panda-R32D-loop/rollout.py").read_text()
def replace(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old,new)
s = s.replace('version=="D"', 'version=="combined"').replace('/tmp/panda-r32d-', '/tmp/panda-r33a-tf-')
replace('    for file,h in read(J/"deployment.json")["files"].items(): assert sha(J/"full"/file)==h',
        '    assert sha(J/"weights/combined/all.pt")==read(J/"deployment.json")["combined_sha256"]')
replace('        capture_grid(cam,obs,path)', '''        public = clean(obs)
        ticket = public["contact"]["pending"]
        contact = dict(states=public["contact"]["states"],pending=ticket)
        fb = public.get("previous_result") or {}
        feedback = {k:fb.get(k) for k in ("accepted","safety_abort","reason","executed_steps")}
        path.with_suffix(".public.json").write_text(json.dumps(dict(contact=contact,feedback=feedback)))
        capture_grid(cam,obs,path)''')
(here / "rollout.py").write_text(s)
