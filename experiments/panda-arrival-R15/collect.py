"""Replay a train-only model prefix, execute a native R13 draw, then take over at arrival."""

import os
import sys
import time
import numpy as np
import json
from common import A, H, J, PARENT, check_layout, geom, read, save, sha

case, idx, attempt = sys.argv[1:4]
i0 = int(idx)
ref = H / case
assert case in ("0-R8", "0-R10", "16-R10", "16-R8")
out = J / f"clip-{case}-{idx}-{attempt}"
d = ref / "retest/decisions"
layout = read(d / "session.json")["layout"]
check_layout(layout)
seed = read(ref / "retest/binding.json")["arguments"]["seed"]
src = A / "src"
os.chdir(src)
sys.path[:0] = list(map(str, [src, src / "tests", H]))
from prefix_plan import install

current = -1
done = False


def choose(i, obs, task):
    global current, done
    current = i
    if i <= i0:
        tag = f"decision-{i:06}"
        old = read(d / (tag + "-request.json"))["observation"]
        for k, v in old.items():
            assert json.dumps(obs[k], sort_keys=True, default=lambda x: x.tolist()) == json.dumps(
                v, sort_keys=True
            ), (i, k)
        with np.load(d / (tag + ".npz")) as a:
            for k in a.files:
                assert np.array_equal(a[k], obs[k] if k in obs else obs["images"][k]), (i, k)
        if i < i0:
            return read(d / (tag + ".json"))["payload"]
        path = J / f"draw-{case}-{idx}-{attempt}.json"
        for _ in range(1200):
            if path.is_file():
                break
            time.sleep(1)
        draw = read(path)
        assert draw["weights"] == PARENT and draw["obs_sha"] == sha(d / (tag + ".npz"))
        return draw["payload"]
    frame = task.factory_trace[-1]
    g = geom(np.array(frame["poses"][0]), layout)
    if i == i0 + 1:
        before = read(J / f"draw-{case}-{idx}-{attempt}.json")["start"]
        save(out / "arrival.json", dict(event=i, before=before, actual=g, step=obs["sim_step"]))
        assert obs["previous_result"]["accepted"] and obs["previous_result"]["executed_steps"] > 0
        assert before["xy_mm"] - g["xy_mm"] >= 15 and g["xy_mm"] <= 25 and -0.9999 <= g["gap_mm"] <= 0.3, (
            "arrival missed",
            before,
            g,
        )
        assert frame["states"] == ["HELD"] * 3 and obs["contact"]["pending"] is None
    op = "begin_release" if i == i0 + 1 else "continue_release"
    if i > i0 + 1 and not obs["previous_result"]["accepted"]:
        raise ValueError("Teacher release refused")
    if i > i0 + 1 and obs["contact"]["pending"] is None:
        assert frame["states"] == ["FREE", "HELD", "HELD"]
        arr = np.asarray(obs["control_target"]).reshape(3, 8).copy()
        for k in range(3):
            arr[k, 7] = obs["contact"]["gripper_targets"][f"arm_{k}"]
        if all(f["states"][0] == "FREE" for f in task.factory_trace[-110:]):
            done = True
        return dict(
            kind="move",
            action_type="qpos",
            action=arr.ravel().tolist(),
            holding=[dict(arm=f"arm_{k}", object=f"block_{k}") for k in (1, 2)],
        )
    return dict(
        kind="contact",
        duration_steps=100,
        requests=[dict(arm="arm_0", object="block_0", support="table", op=op)],
    )


if case.startswith("16-"):
    install(H, None, ref, 40, "probe", lambda: current + 1)
runner = src / "scripts/run_panda_dp.py"
s = runner.read_text()
a = s.index("    if args.mode=='replay':")
b = s.index("    settle = None", a)
s = s[:a] + "    assert Path(args.reference)==d\n" + s[b:]
a = s.index("                if index>=len(reference)")
b = s.index("            elapsed=", a)
s = s[:a] + "                payload=choose(index,obs,task)\n" + s[b:]
s = s.replace("if status=='success':break", "if status=='success' or finished():break")
sys.argv = [
    str(runner),
    "--mode",
    "replay",
    "--reference",
    str(d),
    "--seed",
    str(seed),
    "--output",
    str(out),
]
exec(
    compile(s, str(runner), "exec"),
    dict(__file__=str(runner), __name__="__main__", choose=choose, d=d, finished=lambda: done),
)
