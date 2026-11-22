"""Validate actual physics before admitting a teacher clip and retaining its public context."""

import sys
import numpy as np
from common import A, J, R, read, save, sha, check_layout

sys.path[:0] = [str(A / "src"), str(R)]
from evidence import rows, blue, releases
from policy.robofactory_dp_panda.codec import encode_payload


def verify(run):
    r = read(run / "arrival.json")
    d = run / "retest"
    ds = d / "decisions"
    res = read(d / "result.json")
    assert (
        res["error"] is None
        and res["source_unchanged"]
        and res["validation"]["passed"]
        and res["timing"]["passed"]
    )
    assert not res["terminal"]["safety_abort"] and res["terminal"]["pending"] is None
    scene = read(ds / "session.json")
    assert scene["label_source"] == "scripted_teacher"
    check_layout(scene["layout"])
    assert scene["layout"]["layout_id"] == r["scene"]
    rs = rows(d)
    cut = r["event"]
    last = rs[-1]["end_step"]
    assert releases(rs) == [cut]
    assert not any(
        q.get("op") == "begin_release"
        for row in rs[:cut]
        for q in row["payload"].get("requests", [])
    )
    before, step = rs[cut - 1]["observation_step"], rs[cut]["observation_step"]
    measure = blue(
        d,
        rs[cut - 3]["observation_step"],
        last,
        teacher=True,
        decision_steps=[rec["observation_step"] for rec in rs[cut - 3 : cut + 1]],
    )
    trace = measure["boundaries"]
    assert len(trace) == 4 and step == r["step"] and trace[step]["state"] == "HELD"
    for t, key in [(before, "before"), (step, "actual")]:
        for k in ["xy_mm", "gap_mm"]:
            assert abs(trace[t][k] - r[key][k]) < 1e-7
    assert -1 <= trace[step]["gap_mm"] <= 0.3 and trace[step]["xy_mm"] < 25
    assert all(
        trace[row["observation_step"]]["gap_mm"] > 0.3 for row in rs[cut - 3 : cut]
    )
    gain = trace[before]["xy_mm"] - trace[step]["xy_mm"]
    descent = trace[before]["gap_mm"] - trace[step]["gap_mm"]
    final = rs[cut - 1]
    assert (
        final["returned_accepted"]
        and final["end_step"] == step
        and final["feedback"]["executed_steps"] > 0
    )
    if r["family"] == "horizontal":
        assert gain >= 30 and final["payload"]["action_type"] == "qpos"
    else:
        assert (
            r["family"] == "ee"
            and descent >= 25
            and final["payload"]["action_type"] == "ee"
        )
    for n, op in enumerate(("begin_release", "continue_release", "continue_release")):
        row = rs[cut + n]
        assert row["payload"] == dict(
            kind="contact",
            duration_steps=100,
            requests=[dict(op=op, arm="arm_0", object="block_0", support="table")],
        )
        assert (
            row["positive_label"]
            and row["returned_accepted"]
            and row["feedback"]["executed_steps"] == 100
        )
    assert measure["stable_steps"] >= 100 and measure["first_100_step"] > step
    records = []
    for i in range(cut - 3, len(rs)):
        tag = f"decision-{i:06}"
        row = rs[i]
        p = ds / (tag + ".npz")
        assert i == 0 or rs[i - 1]["end_step"] == row["observation_step"]
        for ext in [".npz", ".json", "-request.json"]:
            assert sha(ds / (tag + ext)) == res["manifest"]["artifacts"][tag + ext]
        obs = read(ds / (tag + "-request.json"))["observation"]
        if i <= cut:
            assert (
                list(obs["contact"]["states"].values()) == ["HELD"] * 3
                and obs["contact"]["pending"] is None
            )
        with np.load(p) as z:
            lab = encode_payload(
                row["payload"],
                dict(obs, ee=z["ee"], control_target=z["control_target"]),
            )
        records.append(
            dict(
                source_event=i,
                observation=obs,
                observation_file=str(p),
                observation_sha256=sha(p),
                positive_label=bool(cut - 1 <= i <= cut + 2 and row["positive_label"]),
                label={
                    k: v.tolist() if hasattr(v, "tolist") else v for k, v in lab.items()
                },
            )
        )
    recent = [
        dict(
            event=row["index"],
            payload=row["payload"],
            accepted=row["returned_accepted"],
            executed_steps=row["feedback"]["executed_steps"],
        )
        for row in rs[cut - 8 : cut]
    ]
    meta = dict(
        **r,
        xy_gain_mm=gain,
        descent_mm=descent,
        last_steps=final["feedback"]["executed_steps"],
        stable_steps=measure["stable_steps"],
        stable_at=measure["first_100_step"],
        recorded_until=last,
        last_event=rs[-1]["index"],
        precontext_steps=[v["observation_step"] for v in rs[cut - 3 : cut]],
        history=recent,
    )
    return dict(id=run.name, split="train", family=r["family"], records=records), meta


def main():
    eps = []
    admitted = {}
    excluded = {}
    for family in ["horizontal", "ee"]:
        for p in sorted(J.glob(family + "-*/retest/result.json")):
            run = p.parent.parent
            try:
                ep, metric = verify(run)
            except (FileNotFoundError, AssertionError, KeyError, ValueError) as error:
                res = read(p)
                excluded[run.name] = dict(
                    error=str(error), terminal=res["error"], timing=res["timing"]
                )
                continue
            if any(
                m["scene"] == metric["scene"] and m["family"] == family
                for m in admitted.values()
            ):
                excluded[run.name] = {
                    "reason": "A verified clip already represents this training layout and family"
                }
                continue
            admitted[run.name] = metric
            eps.append(ep)
    save(J / "admission.json", dict(admitted=admitted, excluded=excluded))
    assert all(sum(e["family"] == f for e in eps) >= 3 for f in ["horizontal", "ee"]), (
        list(admitted)
    )
    assert len({ep["records"][3]["observation_sha256"] for ep in eps}) == len(eps)
    save(J / "dataset.json", dict(episodes=eps))


if __name__ == "__main__":
    main()
