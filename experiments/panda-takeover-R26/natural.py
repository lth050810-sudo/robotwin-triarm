"""Reproduce an archived autonomous training rollout and branch on its measured arrival."""

import json
import os
import sys
import numpy as np
from common import A, B, J, check_layout, geom, read, save, sha

name = sys.argv[1]
case = read(J / "cases.json")[name]
p = B / case["source"]
folder = p / "retest"
scene = read(folder / "decisions/session.json")["layout"]
check_layout(scene)
assert scene["layout_seed"] == 2026111710
cfg = read(folder / "binding.json")["configuration"]
out = J / name
out.mkdir()
src = A / "src"
sys.path[:0] = [str(src), str(src / "tests")]
from policy.robofactory_dp_panda.codec import decode_payload

assert (
    sha(p / "qpos.pt") == case["checkpoint"]
    and sha(p.parent / "control.npz") == case["selector"]
)
(out / "heads.jsonl").symlink_to(p / "heads.jsonl")
d = folder / "decisions"
ledger = []
done = False
cut = case["arrival"]
proof = []


def choose(i, obs, task):
    global done
    assert task.layout_metadata == scene
    if i < cut:
        stem = f"decision-{i:06}"
        original = read(d / (stem + "-request.json"))["observation"]
        for k, v in original.items():
            actual = json.loads(json.dumps(obs[k], default=lambda a: a.tolist()))
            assert actual == v, (i, k)
        with np.load(d / (stem + ".npz")) as data:
            assert all(
                np.array_equal(data[k], obs[k] if k in obs else obs["images"][k])
                for k in data.files
            ), (i, "npz")
        row = read(d / (stem + ".json"))
        predpath = folder / f"prediction-{i:06}.json"
        prediction = read(predpath)
        assert prediction["observation_step"] == obs["sim_step"]
        action = decode_payload(prediction["prediction"], obs)
        assert action == row["payload"], i
        proof.append(i)
        if i < case["start"]:
            return action
        (out / "retest" / predpath.name).symlink_to(predpath)
    f = task.factory_trace[-1]
    assert f["step"] == obs["sim_step"]
    g = geom(np.asarray(f["poses"][0]), scene)
    status = obs["contact"]
    prev = obs["previous_result"]
    if ledger:
        ledger[-1].update(
            accepted=prev["accepted"], steps=prev["executed_steps"], after=g
        )
    if i < cut:
        origin = "model"
    else:
        origin = "teacher"
        if i == cut:
            assert (
                len(proof) == cut
                and ledger[-2]["accepted"] is False
                and ledger[-2]["steps"] == 0
            )
            assert (
                ledger[-1]["origin"] == "model"
                and ledger[-1]["kind"] == "move"
                and prev["accepted"]
                and prev["executed_steps"] > 0
            )
            assert (
                ledger[-1]["before"]["gap_mm"] > 2
                and -1 <= g["gap_mm"] <= 0.3
                and g["xy_mm"] < 25
            )
            assert f["states"] == ["HELD"] * 3 and status["pending"] is None
            save(
                out / "handoff.json",
                dict(
                    event=i,
                    layout=scene["layout_id"],
                    family="reject",
                    model=case["model"],
                    geometry=g,
                    previous=prev,
                    verified_prefix=len(proof),
                    source=case["source"],
                ),
            )
            save(out / "release.json", dict(event=i, geometry=g))
        assert prev["accepted"]
        if i == cut or status["pending"] is not None:
            op = "begin_release" if i == cut else "continue_release"
            action = dict(
                kind="contact",
                duration_steps=100,
                requests=[dict(arm="arm_0", object="block_0", support="table", op=op)],
            )
        else:
            assert f["states"] == ["FREE", "HELD", "HELD"]
            done = all(x["states"][0] == "FREE" for x in task.factory_trace[-120:])
            arr = np.asarray(obs["control_target"]).reshape(3, 8).copy()
            for j in range(3):
                arr[j, 7] = status["gripper_targets"][f"arm_{j}"]
            action = dict(
                kind="move",
                action_type="qpos",
                action=arr.ravel().tolist(),
                holding=[dict(arm=f"arm_{j}", object=f"block_{j}") for j in (1, 2)],
            )
    ledger.append(dict(event=i, origin=origin, kind=action["kind"], before=g))
    save(out / "ledger.json", ledger)
    return action


runner = src / "scripts/run_panda_dp.py"
code = runner.read_text()
lo = code.index("    if args.mode=='replay':")
hi = code.index("    settle = None", lo)
code = code[:lo] + "    assert Path(args.reference)==archive\n" + code[hi:]
lo = code.index("                if index>=len(reference)")
hi = code.index("            elapsed=", lo)
code = code[:lo] + "                payload=choose(index,obs,task)\n" + code[hi:]
code = code.replace(
    "if status=='success':break", "if status=='success' or finished():break"
)
code = code.replace(
    "    config.update(seed=",
    "    config['stack_layout_v1']=layout\n    config.update(seed=",
)
os.chdir(src)
sys.argv = [
    str(runner),
    "--mode",
    "replay",
    "--reference",
    str(d),
    "--seed",
    str(scene["layout_seed"]),
    "--output",
    str(out / "retest"),
]
exec(
    compile(code, str(runner), "exec"),
    dict(
        __file__=str(runner),
        __name__="__main__",
        archive=d,
        layout=cfg["stack_layout_v1"],
        choose=choose,
        finished=lambda: done,
    ),
)
