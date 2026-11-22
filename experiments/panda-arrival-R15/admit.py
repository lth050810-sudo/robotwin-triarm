"""Admit immediate post-model teacher releases with continuous physical evidence."""

import sys
import numpy as np
from common import A, J, PARENT, R, check_layout, read, save, sha

sys.path[:0] = list(map(str, [R, A / "src"]))
from evidence import rows, blue, releases
from policy.robofactory_dp_panda.codec import decode_payload, encode_payload


def verify(run):
    arrival = read(run / "arrival.json")
    cut = arrival["event"]
    folder = run / "retest"
    d = folder / "decisions"
    res = read(folder / "result.json")
    rs = rows(folder)
    assert (
        res["error"] is None
        and res["source_unchanged"]
        and res["validation"]["passed"]
        and res["timing"]["passed"]
    )
    assert res["terminal"]["pending"] is None and not res["terminal"]["safety_abort"]
    scene = read(d / "session.json")["layout"]
    check_layout(scene)
    assert arrival["weights"] == PARENT
    assert (
        scene["layout_id"] == arrival["training_scene"] and cut >= 3 and arrival["model_event"] == cut - 1
    )
    step = rs[cut]["observation_step"]
    assert step == arrival["step"] and arrival["correction_mm"] >= 15
    p = read(folder / f"prediction-{cut - 1:06}.json")
    prev = rs[cut - 1]
    assert (
        prev["observation_step"] == p["observation_step"]
        and prev["end_step"] == step
        and prev["returned_accepted"]
    )
    tag = f"decision-{cut - 1:06}"
    pub = read(d / (tag + "-request.json"))["observation"]
    with np.load(d / (tag + ".npz")) as z:
        literal = decode_payload(p["prediction"], dict(pub, ee=z["ee"], control_target=z["control_target"]))
    assert literal == prev["payload"] and literal["kind"] == "move"
    measure = blue(
        folder,
        rs[cut - 1]["observation_step"],
        rs[-1]["end_step"],
        teacher=True,
        decision_steps=[step, rs[cut - 1]["observation_step"]],
    )
    for s, k in [(step, "actual"), (rs[cut - 1]["observation_step"], "before")]:
        g = measure["boundaries"][s]
        for field in ("xy_mm", "gap_mm"):
            assert abs(g[field] - arrival[k][field]) < 1e-7
    assert measure["stable_steps"] >= 100 and releases(rs[cut:]) == [cut]
    ops = [("begin_release", "continue_release", "continue_release")[j] for j in range(3)]
    for j, op in enumerate(ops):
        r = rs[cut + j]
        assert r["returned_accepted"] and r["feedback"]["executed_steps"] == 100
        assert r["payload"] == dict(
            kind="contact",
            duration_steps=100,
            requests=[dict(op=op, arm="arm_0", object="block_0", support="table")],
        )
    end = next(
        r["index"]
        for r in rs[cut:]
        if r["end_step"] >= measure["first_100_step"] and r["feedback"]["policy_contact"]["pending"] is None
    )
    manifest = res["manifest"]["artifacts"]
    records = []
    if (run / "trials.json").exists():
        origins = {trial["i"]: trial["origin"] for trial in read(run / "trials.json")}
        prefix_source = "training_teacher_setup"
    else:
        model_start = 33 if run.name.startswith("native-0-") else 40
        origins = {j: "model" for j in range(model_start, cut)}
        prefix_source = "R8_prefix"
    for row in rs[cut - 3 : end + 1]:
        j = row["index"]
        tag = f"decision-{j:06}"
        p = d / (tag + ".npz")
        for ext in (".npz", "-request.json", ".json"):
            name = tag + ext
            assert sha(d / name) == manifest[name]
        obs = read(d / (tag + "-request.json"))["observation"]
        if j > cut - 3:
            assert rs[j - 1]["end_step"] == row["observation_step"]
        with np.load(p) as z:
            label = encode_payload(
                row["payload"], dict(obs, ee=z["ee"], control_target=z["control_target"])
            )
        records.append(
            dict(
                source_event=j,
                action_source="release_teacher" if j >= cut else origins.get(j, prefix_source),
                observation=obs,
                observation_file=str(p),
                observation_sha256=sha(p),
                positive_label=j >= cut and row["positive_label"],
                label={k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in label.items()},
            )
        )
    return dict(id=run.name, split="train", records=records), dict(
        **arrival,
        end=end,
        stable_steps=measure["stable_steps"],
        first_stable=measure["first_100_step"],
        prior_steps=[r["observation_step"] for r in rs[cut - 3 : cut]],
        prior_action_sources=[r["action_source"] for r in records[:3]],
        model_prediction_sha256=sha(folder / f"prediction-{cut - 1:06}.json"),
    )


if __name__ == "__main__":
    # Let branches that already reached takeover finish their public release
    # sequence before sealing a batch. Other collection runs are not awaited.
    import time

    arrivals_at_seal = sorted(J.glob("*/arrival.json"))
    for _ in range(90):
        if all((p.parent / "retest/result.json").is_file() for p in arrivals_at_seal):
            break
        time.sleep(2)
    eps = []
    metrics = {}
    skipped = {}
    for p in arrivals_at_seal:
        if not (p.parent / "retest/result.json").is_file():
            continue
        try:
            ep, m = verify(p.parent)
        except (AssertionError, KeyError, ValueError) as e:
            skipped[p.parent.name] = repr(e)
            continue
        eps.append(ep)
        metrics[ep["id"]] = m
    save(J / "admission-review.json", dict(admitted=metrics, skipped=skipped))
    assert len(eps) >= 4 and len({m["training_scene"] for m in metrics.values()}) >= 2
    assert len({e["records"][3]["observation_sha256"] for e in eps}) == len(eps)
    assert not (J / "dataset.json").exists()
    save(J / "dataset.json", dict(episodes=eps))
    save(J / "admission.json", metrics)
