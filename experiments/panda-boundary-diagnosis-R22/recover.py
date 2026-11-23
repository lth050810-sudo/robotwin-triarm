"""Replay the 38 issued public requests and record the missing predecode observation only."""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SRC = BASE / "panda-history-20261120-R2/candidate/src"
REF = BASE / "panda-direction-R21/R21-2026112201/retest/decisions"
OUT = HERE / "capture"
sys.path[:0] = [str(SRC), str(SRC / "tests"), str(BASE / "panda-onpolicy-R13")]
from protocol import read, sha

layout_file = BASE / "panda-onpolicy-R13/layouts.json"
layout = dict(mode="development_manifest", max_offset_m=.01, manifest=str(layout_file),
              manifest_sha256=read(layout_file.parent/"protocol.json")["layout_sha256"])
assert sha(layout_file) == layout["manifest_sha256"]


def capture(i, obs):
    tag = f"decision-{i:06}"
    array_file = REF / f"{tag}.npz"
    keys = read(REF / "decision-000037-request.json")["observation"].keys()
    public = json.loads(json.dumps({k:obs[k] for k in keys}, default=lambda a:a.tolist()))
    if i:
        prev = f"decision-{i-1:06}.json"
        original, replayed = [read(root/prev) for root in (REF, OUT/"decisions")]
        for k in ("payload", "returned_accepted", "observation_step", "end_step"):
            assert original[k] == replayed[k], (i, k)
        for k in ("accepted", "executed_steps", "reason", "sim_step", "safety_abort"):
            assert original["feedback"][k] == replayed["feedback"][k], (i, k)
    if i == 38:
        assert not array_file.exists() and public["sim_step"] == read(REF.parent/"prediction-000038.json")["observation_step"]
        with np.load(REF / "decision-000037.npz") as ref:
            values = {k: obs[k] if k in obs else obs["images"][k] for k in ref.files}
        np.savez_compressed(OUT/"decisions"/(tag+".npz"), **values)
        (OUT/"decisions"/(tag+"-request.json")).write_text(json.dumps(dict(observation=public, captured_before_decode=True)))
        return None
    assert public == read(REF/(tag+"-request.json"))["observation"], i
    with np.load(array_file) as ref:
        for k in ref.files:
            assert np.array_equal(ref[k], obs[k] if k in obs else obs["images"][k]), (i,k)
    return read(REF/(tag+".json"))["payload"]


runner = SRC / "scripts/run_panda_dp.py"
code = runner.read_text()
start, end = code.index("    if args.mode=='replay':"), code.index("    settle = None")
code = code[:start] + "    assert Path(args.reference)==ref\n" + code[end:]
start, end = code.index("                if index>=len(reference)"), code.index("            elapsed=")
code = code[:start] + "                payload=capture(index,obs)\n                if payload is None:break\n" + code[end:]
code = code.replace("    config.update(seed=", "    config['stack_layout_v1']=layout\n    config.update(seed=")
os.chdir(SRC)
sys.argv = [str(runner), "--mode", "replay", "--reference", str(REF), "--seed", "2026112201", "--output", str(OUT)]
exec(compile(code,str(runner),"exec"),dict(__file__=str(runner), __name__="__main__", capture=capture, ref=REF, layout=layout))

