"""Replay a recorded failure and inspect the first rejected shadow sample."""
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ARCHIVE = BASE / "panda-handoff-R11"
SRC = BASE / "panda-history-20261120-R2/candidate/src"
layout = sys.argv[1]
seed, last = {"0": (0, 36), "16": (2026111716, 44)}[layout]
out = HERE / sys.argv[2]
out.mkdir(exist_ok=False)
reference = ARCHIVE / f"{layout}-R10"
decisions = reference / "retest/decisions"
sys.path[:0] = [str(SRC), str(SRC / "tests"), str(ARCHIVE)]
os.chdir(SRC)
from envs.robot.triarm_contact_contract import SupportLease
from prefix_plan import install

current = -1
failure = {}
original = SupportLease.observe


def capture(lease, **evidence):
    try:
        return original(lease, **evidence)
    except ValueError as error:
        if str(error) != "Support penetration":
            raise
        frame = inspect.currentframe().f_back
        while frame is not None:
            local = frame.f_locals
            if frame.f_code.co_name == "classify_shadow" and "support_pair" in local:
                failure.update(pair=sorted(local["support_pair"]), held_key=local["e"]["key"])
            if "u" in local and "result" in local and "subdivisions" in local:
                failure.update(waypoint_coordinate=local["u"],
                               sample_ordinal=local["result"]["samples_checked"] + 1,
                               required=local["result"]["samples_required"],
                               sampled_q=local["q"].tolist())
                break
            frame = frame.f_back
        failure.update(event=current, bottom_m=evidence["bottom"], plane_m=lease.height,
                       allowance_m=lease.depth_limit, kind=lease.kind)
        raise


def choose(index, obs, task):
    global current
    current = index
    tag = f"decision-{index:06}"
    expected = json.loads((decisions / (tag + "-request.json")).read_text())["observation"]
    for key, value in expected.items():
        assert json.dumps(obs[key], sort_keys=True, default=lambda x: x.tolist()) == json.dumps(value, sort_keys=True), (index, key)
    with np.load(decisions / (tag + ".npz")) as arrays:
        for key, value in arrays.items():
            live = obs[key] if key in obs else obs["images"][key]
            assert np.array_equal(value, live), (index, key)
    if index == last:
        SupportLease.observe = capture
    return json.loads((decisions / (tag + ".json")).read_text())["payload"]


if layout == "16":
    install(ARCHIVE, None, reference, 40, "probe", lambda: current + 1)
runner = SRC / "scripts/run_panda_dp.py"
source = runner.read_text()
start = source.index("    if args.mode=='replay':")
end = source.index("    settle = None", start)
source = source[:start] + "    assert Path(args.reference)==decisions\n" + source[end:]
start = source.index("                if index>=len(reference)")
end = source.index("            elapsed=", start)
source = source[:start] + "                payload=choose(index,obs,task)\n" + source[end:]
assert source.count("if status=='success':break") == 1
source = source.replace("if status=='success':break", "if status=='success' or reached():break")
sys.argv = [str(runner), "--mode", "replay", "--reference", str(decisions), "--seed",
            str(seed), "--output", str(out / "replay")]
try:
    exec(compile(source, str(runner), "exec"),
         dict(__file__=str(runner), __name__="__main__", decisions=decisions,
              choose=choose, reached=lambda: current == last))
finally:
    if failure:
        (out / "sample.json").write_text(json.dumps(failure, indent=2))
