"""Training-only native policy roll-in and measured teacher takeover using public requests."""

import inspect
import os
import subprocess
import sys
import time
from pathlib import Path

from common import A, B, J, R, check_layout, geom, read, save, sha

stage, name, slot = sys.argv[1:4]
case = read(J / "cases.json")[name]
out = J / name
archive = B / case["source"] / "retest"
cfg = read(archive / "binding.json")["configuration"]
scene = read(archive / "decisions/session.json")["layout"]
check_layout(scene)
assert scene["layout_seed"] not in (2026111711, 2026111714, 11003)
src = A / "src"
sys.path[:0] = [str(src), str(src / "tests"), str(A / "upstream")]
sock = Path(f"/tmp/triarm-r26-{name}.sock")
weights = (
    B
    / {"R24": "panda-interval-R24", "R15": "panda-arrival-R15"}[case["model"]]
    / "trained.pt"
)


def run():
    out.mkdir()

    def spawn(part, exe, log):
        return subprocess.Popen(
            [str(exe), "-Bu", __file__, part, name, slot],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=slot),
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    with (
        (out / "server.log").open("x") as server_log,
        (out / "sim.log").open("x") as sim_log,
    ):
        server = spawn(
            "serve", B / "panda-dp-20261116-SayUOp/venv/bin/python", server_log
        )
        try:
            for _ in range(900):
                if sock.exists():
                    break
                assert server.poll() is None
                time.sleep(0.25)
            assert sock.exists()
            spawn(
                "sim", "/root/robotwin-runtime-20261024/venv/bin/python", sim_log
            ).wait()
            assert (out / "retest/result.json").exists()
        finally:
            server.terminate()
            server.wait()
            sock.unlink(missing_ok=True)


def serve_policy():
    from policy.robofactory_dp_panda import serve
    from policy.robofactory_dp_panda.request_history import fields

    load = serve.load_checkpoint
    assert sha(weights) == read(weights.parent / "training.json")["weights"]

    def wrapped(path, device):
        net, meta = load(path, device)
        frozen, _ = load(R / "trained.pt", device)
        native_condition = net.diffusion_condition
        net.diffusion_condition = lambda ctx, _: native_condition(
            ctx, frozen.heads(ctx)[0]
        )
        predict = net.predict_request
        i = 0

        def issued(obs, generator, **kwargs):
            nonlocal i
            history = inspect.getclosurevars(net.decision_selector).nonlocals["history"]
            history.rows.clear()
            for j in range(max(0, i - 8), i):
                row = read(out / f"retest/decisions/decision-{j:06}.json")
                history.append(*fields(row["payload"]), row["feedback"])
            i += 1
            return predict(obs, generator, **kwargs)

        net.predict_request = issued
        return net, meta

    serve.load_checkpoint = wrapped
    sys.argv = [
        "serve",
        "--checkpoint",
        str(weights),
        "--socket",
        str(sock),
        "--seed",
        str(case["seed"]),
        "--selector",
        str(B / "panda-immediate-R8/history.npz"),
        "--audit-dir",
        str(out),
    ]
    serve.main()


def simulate():
    import numpy as np
    import xml.etree.ElementTree as ET
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from policy.robofactory_dp_panda.codec import decode_payload

    source = B / "panda-penetration-R12/geometry.py"
    code = source.read_text()
    scope = dict(np=np, ET=ET, Rotation=Rotation, Path=Path)
    exec(
        compile(
            code[code.index("def transform") : code.index("def calculate")],
            str(source),
            "exec",
        ),
        scope,
    )
    fk = scope["hand_fk"](cfg)
    ledger = []
    takeover = release = None
    done = False

    def act(i, obs, task, pred):
        nonlocal takeover, release, done
        if i < case["start"]:
            assert task.layout_metadata == scene
            return read(archive / f"decisions/decision-{i:06}.json")["payload"]
        frame = task.factory_trace[-1]
        assert task.layout_metadata == scene and frame["step"] == obs["sim_step"]
        m = np.array(frame["poses"][0])
        g = geom(m, scene)
        status = obs["contact"]
        prev = obs["previous_result"]
        held = frame["states"] == ["HELD"] * 3 and status["pending"] is None
        ready = held and g["xy_mm"] < 25 and -1 <= g["gap_mm"] <= 0.3
        if ledger:
            ledger[-1].update(
                accepted=prev["accepted"], steps=prev["executed_steps"], after=g
            )
        high = 3 < g["gap_mm"] <= case.get("target", 80) and g["xy_mm"] < 55
        if takeover is None and held and ledger:
            ran = ledger[-1]["origin"] == "model"
            accepted_move = (
                ran
                and prev["accepted"]
                and prev["executed_steps"] > 0
                and ledger[-1]["kind"] == "move"
            )
            refusal = ran and not prev["accepted"] and prev["executed_steps"] == 0
            native_arrival = (
                case.get("native_arrival", False)
                and ready
                and accepted_move
                and len(ledger) >= 2
                and ledger[-2]["origin"] == "model"
                and not ledger[-2]["accepted"]
                and ledger[-2]["steps"] == 0
                and ledger[-1]["before"]["gap_mm"] > 2
            )
            if (
                (case["family"] == "high" and high and accepted_move)
                or (
                    case["family"] == "reject"
                    and not case.get("native_arrival", False)
                    and refusal
                    and 2 < g["gap_mm"] <= 65
                    and g["xy_mm"] < 40
                )
                or native_arrival
            ):
                takeover = i
                save(
                    out / "handoff.json",
                    dict(
                        event=i,
                        family=case["family"],
                        geometry=g,
                        previous=prev,
                        layout=scene["layout_id"],
                        model=case["model"],
                        source=case["source"],
                    ),
                )
        origin = "model"
        if takeover is None:
            save(out / "ledger.json", ledger)
            assert i < case["start"] + 35 and held, (
                "no eligible takeover before leaving the collection phase"
            )
            payload = decode_payload(pred, obs)
        else:
            origin = "teacher"
            if not prev["accepted"] and i > takeover:
                raise ValueError(f"Teacher request refused: {prev}")
            if (
                case["family"] == "reject"
                and release is None
                and i == takeover + 1
                and not ready
            ):
                save(out / "miss.json", dict(geometry=g, previous=prev))
                raise ValueError("Single descent did not arrive")
            if ready and release is None:
                release = i
                save(out / "release.json", dict(event=i, geometry=g))
            if release is not None and (i == release or status["pending"] is not None):
                op = "begin_release" if i == release else "continue_release"
                payload = dict(
                    kind="contact",
                    duration_steps=100,
                    requests=[
                        dict(arm="arm_0", object="block_0", support="table", op=op)
                    ],
                )
            else:
                arr = np.array(obs["control_target"]).reshape(3, 8).copy()
                for j in range(3):
                    arr[j, 7] = status["gripper_targets"][f"arm_{j}"]
                holding = [
                    dict(arm=f"arm_{j}", object=f"block_{j}")
                    for j in range(3)
                    if frame["states"][j] == "HELD"
                ]
                if release is None:
                    assert held and i < takeover + 12
                    holding[0]["support"] = "table"
                    # Preserve the measured wrist orientation and use the actual held block for the teacher label.
                    delta = np.asarray(scene["stack_xy"]) - m[:2, 3]
                    dz = case.get("bias_mm", 0.02) - g["gap_mm"]
                    if case["family"] == "high" and i == takeover:
                        dz = max(dz, -max(2, min(12, g["gap_mm"] * 0.65)))
                    delta = np.r_[delta, 0.001 * dz]
                    q = np.asarray(frame["arm_feedback"][0]["tracking"]["measured"])
                    start = fk(q)

                    def residual(v):
                        pose = fk(v)
                        return np.r_[
                            pose[:3, 3] - start[:3, 3] - delta,
                            0.22
                            * Rotation.from_matrix(
                                start[:3, :3].T @ pose[:3, :3]
                            ).as_rotvec(),
                            0.0004 * (v - q),
                        ]

                    fit = least_squares(residual, q, bounds=(q - 0.7, q + 0.7))
                    assert fit.success and np.linalg.norm(residual(fit.x)[:3]) < 0.0008
                    arr[0, :7] = fit.x
                else:
                    assert (
                        frame["states"] == ["FREE", "HELD", "HELD"]
                        and status["pending"] is None
                    )
                    done = all(
                        f["states"][0] == "FREE" for f in task.factory_trace[-120:]
                    )
                payload = dict(
                    kind="move",
                    action_type="qpos",
                    action=arr.ravel().tolist(),
                    holding=holding,
                )
        ledger.append(dict(event=i, origin=origin, kind=payload["kind"], before=g))
        save(out / "ledger.json", ledger)
        return payload

    runner = src / "scripts/run_panda_dp.py"
    code = runner.read_text().replace(
        "    config.update(seed=",
        "    config['stack_layout_v1']=layout\n    config.update(seed=",
    )
    code = code.replace(
        "payload=decode_payload(prediction,obs,observed_holding=args.observed_holding)",
        "payload=act(index,obs,task,prediction)",
    )
    code = code.replace(
        "if status=='success':break", "if status=='success' or finished():break"
    )
    os.chdir(src)
    sys.argv = [
        str(runner),
        "--mode",
        "model",
        "--seed",
        str(scene["layout_seed"]),
        "--include-time",
        "--rotation-representation",
        "matrix6d",
        "--copy-lag-feedback",
        "--opening-targets",
        "--socket",
        str(sock),
        "--output",
        str(out / "retest"),
    ]
    exec(
        compile(code, str(runner), "exec"),
        dict(
            __file__=str(runner),
            __name__="__main__",
            layout=cfg["stack_layout_v1"],
            act=act,
            finished=lambda: done,
        ),
    )


if __name__ == "__main__":
    {"run": run, "serve": serve_policy, "sim": simulate}[stage]()
