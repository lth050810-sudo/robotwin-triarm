"""Collect first eligible teacher takeover on a native R13 trajectory on a training layout."""

import os
import subprocess
import sys
import time
from pathlib import Path
from common import A, B, H, J, PARENT, R, check_layout, geom, read, save, sha

stage, scene_id, rng, slot = sys.argv[1:5]
ref = H / (scene_id + "-R8") / "retest"
scene = read(ref / "decisions/session.json")["layout"]
check_layout(scene)
cut = {"0": 33, "16": 40}[scene_id]
seed = read(ref / "binding.json")["arguments"]["seed"]
out = J / f"native-{scene_id}-{rng}"
sock = Path(f"/tmp/arrival15-{scene_id}-{rng}.sock")
src = A / "src"
sys.path[:0] = list(map(str, [src, src / "tests", A / "tools", A / "upstream", H]))
if stage == "run":
    out.mkdir()
    with (out / "serve.log").open("x") as ss, (out / "sim.log").open("x") as sl:

        def start(exe, part, log):
            return subprocess.Popen(
                [str(exe), "-B", "-u", __file__, part, scene_id, rng, slot],
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=slot),
                stdout=log,
                stderr=subprocess.STDOUT,
            )

        p = start(B / "panda-dp-20261116-SayUOp/venv/bin/python", "serve", ss)
        try:
            for _ in range(450):
                if sock.exists():
                    break
                assert p.poll() is None
                time.sleep(0.4)
            assert sock.exists()
            start("/root/robotwin-runtime-20261024/venv/bin/python", "sim", sl).wait()
            assert (out / "retest/result.json").exists()
        finally:
            p.terminate()
            p.wait()
            sock.unlink(missing_ok=True)
elif stage == "serve":
    import numpy as np
    from policy.robofactory_dp_panda import serve

    assert sha(R / "trained.pt") == PARENT
    load = serve.load_checkpoint

    def wrapped(path, device):
        model, meta = load(path, device)
        native = model.predict_request
        index = 0

        def predict(obs, generator, **kwargs):
            nonlocal index
            pred = native(obs, generator, **kwargs)
            if index < cut:
                v = read(ref / f"prediction-{index:06}.json")["prediction"]
                pred = {k: np.asarray(x) if isinstance(x, list) else x for k, x in v.items()}
            index += 1
            return pred

        model.predict_request = predict
        return model, meta

    serve.load_checkpoint = wrapped
    sys.argv = [
        "serve",
        "--checkpoint",
        str(R / "trained.pt"),
        "--socket",
        str(sock),
        "--seed",
        rng,
        "--selector",
        str(B / "panda-immediate-R8/history.npz"),
        "--audit-dir",
        str(out),
    ]
    serve.main()
elif stage == "sim":
    os.chdir(src)
    import numpy as np
    from prefix_plan import install
    from policy.robofactory_dp_panda.codec import decode_payload

    prev = None
    handoff = None
    current = -1
    done = False

    def choose(i, obs, task, prediction):
        global current, prev, handoff, done
        current = i
        if i < cut:
            return read(ref / f"decisions/decision-{i:06}.json")["payload"]
        frame = task.factory_trace[-1]
        assert frame["step"] == obs["sim_step"]
        g = geom(np.asarray(frame["poses"][0]), scene)
        state = frame["states"]
        last = obs["previous_result"]
        if (
            handoff is None
            and prev is not None
            and prev["move"]
            and last["accepted"]
            and last["executed_steps"] > 0
        ):
            before = prev["geometry"]
            correction = float(
                np.hypot(before["xy_mm"], max(0, before["gap_mm"]))
                - np.hypot(g["xy_mm"], max(0, g["gap_mm"]))
            )
            if (
                correction >= 15
                and g["xy_mm"] <= 25
                and -1 <= g["gap_mm"] <= 0.3
                and state == ["HELD"] * 3
                and obs["contact"]["pending"] is None
            ):
                handoff = i
                save(
                    out / "arrival.json",
                    dict(
                        event=i,
                        step=frame["step"],
                        before=before,
                        actual=g,
                        correction_mm=correction,
                        model_event=i - 1,
                        training_scene=scene["layout_id"],
                        rng=int(rng),
                        weights=PARENT,
                    ),
                )
        if handoff is None:
            payload = decode_payload(prediction, obs)
            prev = dict(move=payload["kind"] == "move", geometry=g)
            return payload
        if i > handoff and not last["accepted"]:
            raise ValueError("immediate teacher request refused")
        if i == handoff or obs["contact"]["pending"] is not None:
            op = "begin_release" if i == handoff else "continue_release"
            return dict(
                kind="contact",
                duration_steps=100,
                requests=[dict(arm="arm_0", object="block_0", support="table", op=op)],
            )
        assert state == ["FREE", "HELD", "HELD"]
        arr = np.asarray(obs["control_target"]).reshape(3, 8).copy()
        for j in range(3):
            arr[j, 7] = obs["contact"]["gripper_targets"][f"arm_{j}"]
        done = all(f["states"][0] == "FREE" for f in task.factory_trace[-110:])
        return dict(
            kind="move",
            action_type="qpos",
            action=arr.ravel().tolist(),
            holding=[dict(arm=f"arm_{j}", object=f"block_{j}") for j in (1, 2)],
        )

    if scene_id == "16":
        install(H, None, ref.parent, cut, "probe", lambda: current + 1)
    runner = src / "scripts/run_panda_dp.py"
    s = runner.read_text().replace(
        "payload=decode_payload(prediction,obs,observed_holding=args.observed_holding)",
        "payload=choose(index,obs,task,prediction)",
    )
    s = s.replace("if status=='success':break", "if status=='success' or finished():break")
    sys.argv = [
        str(runner),
        "--mode",
        "model",
        "--seed",
        str(seed),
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
        compile(s, str(runner), "exec"),
        dict(__file__=str(runner), __name__="__main__", choose=choose, finished=lambda: done),
    )
