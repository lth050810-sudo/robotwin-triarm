"""Training-only low lateral starts followed by uninterrupted frozen R15 decisions."""

import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R15 = HERE.parent / "panda-arrival-R15"
sys.path.insert(0, str(R15))
from common import geom, save

THRESHOLD_MM = 30
BLOCKS = 6
MODEL_STEPS = 5


def collector(namespace):
    """The setup acts once per block. Every subsequent policy request is literal."""
    out = namespace["out"]
    scene = namespace["scene"]
    cut = namespace["cut"]
    teacher = namespace["teacher"]
    rng = namespace["rng"]
    decode = namespace["decode_payload"]
    offset = namespace["offset_target"]
    ledger = []
    release = None
    done = False

    def choose(i, obs, task, pred):
        nonlocal release, done
        if i < cut:
            return teacher.choose(obs)
        frame = task.factory_trace[-1]
        assert frame["step"] == obs["sim_step"]
        matrix = np.asarray(frame["poses"][0])
        g = geom(matrix, scene)
        feedback = obs["previous_result"]
        if ledger and ledger[-1]["event"] == i - 1:
            last = ledger[-1]
            last.update(accepted=feedback["accepted"], steps=feedback["executed_steps"], after=g)
            save(out / "ledger.json", ledger)
        history = ledger[-3:]
        continuous = len(history) == 3 and all(
            r["origin"] == "model" and r["kind"] == "move" and r["accepted"] and r["steps"] > 0
            for r in history
        )
        ready = (
            frame["states"] == ["HELD"] * 3
            and obs["contact"]["pending"] is None
            and g["xy_mm"] < 25
            and -1 <= g["gap_mm"] <= 0.3
        )
        if (
            release is None
            and continuous
            and ready
            and history[-1]["before"]["xy_mm"] - g["xy_mm"] >= THRESHOLD_MM
        ):
            release = i
            save(
                out / "candidate.json",
                dict(
                    event=i,
                    first_model_action=i - 3,
                    geometry=g,
                    last_before=history[-1]["before"],
                    layout=scene["layout_id"],
                ),
            )
        if release is not None:
            if i > release and not feedback["accepted"]:
                raise ValueError("Teacher release refused")
            if i == release or obs["contact"]["pending"] is not None:
                op = "begin_release" if i == release else "continue_release"
                return dict(
                    kind="contact",
                    duration_steps=100,
                    requests=[dict(arm="arm_0", object="block_0", support="table", op=op)],
                )
            assert frame["states"] == ["FREE", "HELD", "HELD"]
            done = all(f["states"][0] == "FREE" for f in task.factory_trace[-110:])
            arr = np.asarray(obs["control_target"]).reshape(3, 8).copy()
            for j in range(3):
                arr[j, 7] = obs["contact"]["gripper_targets"][f"arm_{j}"]
            return dict(
                kind="move",
                action_type="qpos",
                action=arr.ravel().tolist(),
                holding=[dict(arm=f"arm_{j}", object=f"block_{j}") for j in (1, 2)],
            )
        phase = (i - cut) % (MODEL_STEPS + 1)
        if i >= cut + BLOCKS * (MODEL_STEPS + 1):
            raise ValueError("Completed training collection budget")
        if phase == 0 and frame["states"] == ["HELD"] * 3 and obs["contact"]["pending"] is None:
            arr = np.asarray(obs["control_target"]).reshape(3, 8).copy()
            for j in range(3):
                arr[j, 7] = obs["contact"]["gripper_targets"][f"arm_{j}"]
            angle = rng.uniform(-np.pi, np.pi)
            xy = rng.uniform(0.035, 0.052) * np.array([np.cos(angle), np.sin(angle)])
            gap = rng.uniform(0.007, 0.025)
            delta = np.r_[np.asarray(scene["stack_xy"]) + xy - matrix[:2, 3], gap - g["gap_mm"] * 0.001]
            q = np.asarray(frame["arm_feedback"][0]["tracking"]["measured"])
            arr[0, :7] = offset(q, delta)
            holding = [dict(arm=f"arm_{j}", object=f"block_{j}") for j in range(3)]
            holding[0]["support"] = "table"
            p = dict(kind="move", action_type="qpos", action=arr.ravel().tolist(), holding=holding)
            origin = "setup"
        else:
            p = decode(pred, obs)
            origin = "model"
        ledger.append(dict(event=i, origin=origin, kind=p["kind"], before=g))
        save(out / "ledger.json", ledger)
        return p

    return choose, lambda: done


def run():
    # Retain the audited public runner, server transport and issued-action history.
    source = (R15 / "warm.py").read_text()
    assert (
        hashlib.sha256(source.encode()).hexdigest()
        == "5bd77a2cb04bc241fa6fb66eb044eb46f46ce2a8f89d3abfe90261a2a17aecad"
    )

    def replace(before, after):
        nonlocal source
        assert source.count(before) == 1, before
        source = source.replace(before, after)

    replace('out = J / f"{group}-{seed}-{draw}"', 'out = HERE / f"train-{seed}-{draw}"')
    replace('f"/tmp/arrival15-{seed}-{draw}.sock"', 'f"/tmp/window16-{seed}-{draw}.sock"')
    replace('str(R / "trained.pt"),', 'str(R15 / "trained.pt"),')
    replace(
        "predict = model.predict_request",
        """assert sha(R15/"trained.pt")==read(R15/"training.json")["weights"]
        frozen,_=load(R/"trained.pt",device)
        native_condition=model.diffusion_condition
        model.diffusion_condition=lambda ctx,_:native_condition(ctx,frozen.heads(ctx)[0])
        predict = model.predict_request""",
    )
    start = source.index("    def choose(i, obs, task, prediction):")
    end = source.index("    runner = src", start)
    source = source[:start] + "    choose, finished=collector(globals())\n" + source[end:]
    replace("finished=lambda: done", "finished=finished")
    exec(
        compile(source, str(R15 / "warm.py"), "exec"),
        dict(
            __file__=str(HERE / "collect.py"), __name__="__main__", HERE=HERE, R15=R15, collector=collector
        ),
    )


if __name__ == "__main__":
    run()
