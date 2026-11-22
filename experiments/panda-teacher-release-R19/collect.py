"""Training-only teacher, public action requests and real physics for both arrival families."""

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from common import A, B, J, check_layout, geom, read, save

family, suffix, trial = sys.argv[1:4]
assert family in {"horizontal", "ee"}
seed = 2026111700 + int(suffix)
src = A / "src"
os.chdir(src)
sys.path[:0] = [str(src), str(src / "tests")]
from panda_scripted_teacher import ScriptedTeacher

parent_root = B / "panda-teacher20-20261117-9qr3up_n"
(episode,) = [
    ep
    for ep in read(parent_root / "data20/manifest.json")["episodes"]
    if ep["split"] == "train" and ep["id"].startswith(f"teacher-{seed}-")
]
parent = parent_root / "runs" / episode["id"]
cfg = read(parent / "binding.json")
scene = read(parent / "decisions/session.json")["layout"]
check_layout(scene)
assert read(parent / "result.json")["passed"]
teacher = ScriptedTeacher(cfg["script"])
release = next(
    r["source_decision"]
    for r in episode["records"]
    if r["positive_label"] and r["label"]["kind"] == 6
)
d = parent / "decisions"


def recorded(i):
    with np.load(d / f"decision-{i:06}.npz") as z:
        return z["ee"][0].copy()


goal = recorded(release)
# Branch during the original descent before any release attempt.
first_attempt = next(
    i
    for i in range(release + 1)
    if any(
        r["op"] == "begin_release"
        for r in read(d / f"decision-{i:06}.json")["payload"].get("requests", [])
    )
)
cut = next(
    i
    for i in range(first_attempt - 1, 1, -1)
    if 0.022 < recorded(i)[2] - goal[2] < 0.065
)
out = J / f"{family}-{suffix}-{trial}"
out.mkdir()
source = B / "panda-penetration-R12/geometry.py"
body = source.read_text()
scope = dict(np=np, ET=ET, Rotation=Rotation, Path=Path)
exec(
    compile(
        body[body.index("def transform") : body.index("def calculate")],
        str(source),
        "exec",
    ),
    scope,
)
fk = scope["hand_fk"](cfg["configuration"])
angle = {1: 0.35, 4: 1.15, 7: 2.95, 12: -1.05}.get(int(suffix), 0.4 * int(suffix))
base_angle = float(os.getenv("PANDA_STAGE_ANGLE", str(angle)))
goals = (
    [(-3, 24), (44 + int(suffix) % 4, 21), (2, 0.15)]
    if family == "horizontal"
    else [(18, 29), (3, 37 + int(suffix) % 4), (4, 0.15)]
)
state = dict(
    phase=0,
    arrival=None,
    finished=False,
    bias_mm=float(os.getenv("PANDA_Z_BIAS_MM", "0")),
    attempt=1,
)
events = []


def choose(i, obs, task):
    if i < cut:
        return teacher.choose(obs)
    frame = task.factory_trace[-1]
    assert frame["step"] == obs["sim_step"]
    m = np.asarray(frame["poses"][0])
    g = geom(m, scene)
    status = obs["contact"]
    last = obs["previous_result"]
    if i == cut:
        assert list(status["states"].values()) == ["HELD"] * 3 and g["gap_mm"] > 10
    if i > cut and not last["accepted"]:
        raise ValueError(f"Teacher request refused: {last}")
    if state["arrival"] is None and state["phase"] == 3:
        before = events[-1]["geometry"]
        valid = g["xy_mm"] < 25 and -1 <= g["gap_mm"] <= 0.3
        if valid:
            assert (
                before["xy_mm"] - g["xy_mm"] >= 30
                if family == "horizontal"
                else before["gap_mm"] - g["gap_mm"] >= 25
            )
            state["arrival"] = i
            save(
                out / "arrival.json",
                dict(
                    family=family,
                    event=i,
                    scene=scene["layout_id"],
                    before=before,
                    actual=g,
                    step=frame["step"],
                    parent=episode["id"],
                    attempt=state["attempt"],
                ),
            )
        else:
            if state["attempt"] >= 8 or g["xy_mm"] >= 25:
                raise ValueError(f"Arrival outside window: {g}")
            # Calibrate the TRAINING teacher's next entire physical approach on the observed tracking error.
            state["bias_mm"] += float(np.clip(-0.15 - g["gap_mm"], -2.5, 2.5))
            state["phase"] = 0
            state["attempt"] += 1
    if state["arrival"] is not None:
        start = state["arrival"]
        if i == start or status["pending"] is not None:
            op = "begin_release" if i == start else "continue_release"
            return dict(
                kind="contact",
                duration_steps=100,
                requests=[dict(arm="arm_0", object="block_0", support="table", op=op)],
            )
        assert frame["states"] == ["FREE", "HELD", "HELD"]
        state["finished"] = True
        arr = np.array(obs["control_target"]).reshape(3, 8).copy()
        for j in range(3):
            arr[j, 7] = status["gripper_targets"][f"arm_{j}"]
        return dict(
            kind="move",
            action_type="qpos",
            action=arr.ravel().tolist(),
            holding=[dict(arm=f"arm_{j}", object=f"block_{j}") for j in (1, 2)],
        )
    assert frame["states"] == ["HELD"] * 3 and status["pending"] is None
    phase = state["phase"]
    x, z = goals[phase]
    angle = base_angle + ((state["attempt"] - 1) * 0.65 if trial != "a" else 0)
    direction = np.array([np.cos(angle), np.sin(angle)])
    if trial != "a":
        state["bias_mm"] = max(-0.65, state["bias_mm"])

    if phase == 2:
        z += state["bias_mm"]
    delta = np.r_[
        np.asarray(scene["stack_xy"]) + 0.001 * x * direction - m[:2, 3],
        0.001 * (z - g["gap_mm"]),
    ]
    kind = "ee" if family == "ee" and phase == 2 else "qpos"
    if kind == "ee":
        arr = np.zeros((3, 8))
        arr[:, :7] = obs["ee"]
        arr[0, :3] += delta
    else:
        arr = np.array(obs["control_target"]).reshape(3, 8).copy()
        q = np.asarray(frame["arm_feedback"][0]["tracking"]["measured"])
        reference = fk(q)

        def residual(v):
            t = fk(v)
            return np.r_[
                t[:3, 3] - reference[:3, 3] - delta,
                0.22
                * Rotation.from_matrix(reference[:3, :3].T @ t[:3, :3]).as_rotvec(),
                0.0005 * (v - q),
            ]

        fit = least_squares(residual, q, bounds=(q - 0.65, q + 0.65))
        assert fit.success
        arr[0, :7] = fit.x
    for j in range(3):
        arr[j, 7] = status["gripper_targets"][f"arm_{j}"]
    hold = [dict(arm=f"arm_{j}", object=f"block_{j}") for j in range(3)]
    hold[0]["support"] = "table"
    events.append(
        dict(
            event=i,
            phase=phase,
            attempt=state["attempt"],
            bias_mm=state["bias_mm"],
            geometry=g,
            action=kind,
        )
    )
    save(out / "approaches.json", events)
    state["phase"] += 1
    return dict(
        kind="move", action_type=kind, holding=hold, action=arr.ravel().tolist()
    )


runner = src / "scripts/run_panda_dp.py"
s = runner.read_text()
a = s.index("                if index>=len(reference)")
b = s.index("            elapsed=", a)
s = s[:a] + "                payload=choose(index,obs,task)\n" + s[b:]
s = s.replace(
    "if reference is not None and accepted!=",
    "if reference is not None and index<cut and accepted!=",
)
s = s.replace("if status=='success':break", "if status=='success' or done():break")
s = s.replace(
    "    config.update(seed=",
    "    config['stack_layout_v1']=layout\n    config.update(seed=",
)
s = s.replace(
    "'model' if client else 'interface_probe'",
    "'model' if client else 'scripted_teacher'",
)
sys.argv = [
    str(runner),
    "--mode",
    "replay",
    "--reference",
    str(d),
    "--seed",
    str(seed),
    "--output",
    str(out / "retest"),
]
exec(
    compile(s, str(runner), "exec"),
    dict(
        __file__=str(runner),
        __name__="__main__",
        layout=cfg["configuration"]["stack_layout_v1"],
        choose=choose,
        cut=cut,
        done=lambda: state["finished"],
    ),
)
