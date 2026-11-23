"""Admit only real native roll-ins and successful teacher suffixes with physical stability."""

import sys
import tarfile

import numpy as np

from common import A, J, R, check_layout, read, save, sha

sys.path[:0] = [str(R), str(A / "src")]
from evidence import blue, rows
from policy.robofactory_dp_panda.codec import decode_payload, encode_payload


def verify_run(name, case):
    root = J / name
    folder = root / "retest"
    result = read(folder / "result.json")
    assert result["error"] is None, (result["error"] or "").splitlines()[-1:]
    assert (
        result["timing"]["passed"]
        and result["source_unchanged"]
        and result["validation"]["passed"]
    )
    assert (
        result["terminal"]["pending"] is None and not result["terminal"]["safety_abort"]
    )
    handoff = read(root / "handoff.json")
    arrival = read(root / "release.json")
    cut, rel = handoff["event"], arrival["event"]
    ds = rows(folder)
    scene = read(folder / "decisions/session.json")["layout"]
    check_layout(scene)
    assert scene["layout_seed"] not in (11003, 2026111711, 2026111714)
    assert handoff["layout"] == scene["layout_id"]
    ledger = {r["event"]: r for r in read(root / "ledger.json")}
    manifest = result["manifest"]["artifacts"]
    records = []
    for i in range(min(case["start"], cut - 8), len(ds)):
        stem = f"decision-{i:06}"
        paths = [
            folder / "decisions" / (stem + suffix)
            for suffix in (".npz", "-request.json", ".json")
        ]
        for p in paths:
            assert sha(p) == manifest[p.name]
        obs = read(paths[1])["observation"]
        r = ds[i]
        previous = ds[i - 1]
        assert obs["sim_step"] == r["observation_step"] == previous["end_step"]
        for k in ("accepted", "executed_steps", "sim_step", "safety_abort"):
            assert obs["previous_result"][k] == previous["feedback"][k]
        with np.load(paths[0], allow_pickle=False) as z:
            public = dict(
                obs, ee=z["ee"], control_target=z["control_target"], state=z["state"]
            )
            if case["start"] <= i < cut:
                assert ledger[i]["origin"] == "model"
                prediction = read(folder / f"prediction-{i:06}.json")["prediction"]
                assert decode_payload(prediction, public) == r["payload"], (name, i)
            label = encode_payload(r["payload"], public)
        if i >= cut:
            assert (
                ledger[i]["origin"] == "teacher"
                and r["returned_accepted"]
                and r["feedback"]["executed_steps"] > 0
            )
        if i >= cut - 8:
            records.append(
                dict(
                    source_event=i,
                    observation=obs,
                    observation_file=str(paths[0]),
                    observation_sha256=manifest[paths[0].name],
                    positive_label=i >= cut,
                    label={
                        k: (v.tolist() if hasattr(v, "tolist") else v)
                        for k, v in label.items()
                    },
                    origin=ledger.get(i, {}).get("origin", "prefix"),
                    geometry=ledger.get(i, {}).get("before"),
                    payload=r["payload"],
                    feedback=r["feedback"],
                )
            )
    assert case["start"] < cut <= rel
    prior = ds[cut - 1]
    assert any(
        r["origin"] == "model"
        and r["accepted"]
        and r["steps"] > 0
        and r["kind"] == "move"
        for i, r in ledger.items()
        if i < cut
    )
    if case["family"] == "reject":
        prior = ds[rel - 2]
        assert (
            not prior["returned_accepted"] and prior["feedback"]["executed_steps"] == 0
        )
        assert rel == cut if case.get("native_arrival", False) else rel == cut + 1
        with (
            np.load(folder / "decisions" / f"decision-{rel - 2:06}.npz") as left,
            np.load(folder / "decisions" / f"decision-{rel - 1:06}.npz") as right,
        ):
            assert all(np.array_equal(left[k], right[k]) for k in left.files)
    else:
        assert prior["returned_accepted"] and prior["feedback"]["executed_steps"] > 0
    assert all(
        r["payload"]["holding"]
        and [e["arm"] for e in r["payload"]["holding"]] == ["arm_0", "arm_1", "arm_2"]
        for r in ds[min(cut, rel - 1) : rel]
    )
    assert ds[rel]["payload"] == dict(
        kind="contact",
        duration_steps=100,
        requests=[
            dict(arm="arm_0", object="block_0", support="table", op="begin_release")
        ],
    )
    ops = [e["op"] for r in ds[rel:] for e in r["payload"].get("requests", [])]
    assert ops == ["begin_release", "continue_release", "continue_release"]
    first_move = min(cut, rel - 1)
    steps = [ds[i]["observation_step"] for i in (first_move - 1, first_move, rel)]
    g = blue(folder, min(steps), ds[-1]["end_step"], teacher=True, decision_steps=steps)
    start, end = g["boundaries"][steps[1]], g["boundaries"][steps[-1]]
    assert start["gap_mm"] > 2 and end["xy_mm"] < 25 and -1 <= end["gap_mm"] <= 0.3
    assert (
        g["first_100_step"]
        and g["first_100_step"] > steps[-1]
        and g["stable_steps"] >= 100
    )
    return dict(id=name, split="train", records=records), dict(
        family=case["family"],
        model=case["model"],
        layout=scene["layout_id"],
        seed=scene["layout_seed"],
        first_model=case["start"],
        cut=cut,
        release=rel,
        start=start,
        end=end,
        stable_steps=g["stable_steps"],
        prior_reason=prior["feedback"]["reason"],
        prior_steps=prior["feedback"]["executed_steps"],
        descent_actor=ledger[rel - 1]["origin"],
        native_events=cut - case["start"],
    )


def main():
    episodes = []
    keep = {}
    auxiliary = {}
    extra_episodes = []
    excluded = {}
    seen = {}
    cases = read(J / "cases.json")
    for name, case in sorted(cases.items(), key=lambda pair: pair[1]["model"] != "R24"):
        try:
            ep, meta = verify_run(name, case)
        except (AssertionError, ValueError, KeyError, FileNotFoundError) as exc:
            excluded[name] = str(exc) or type(exc).__name__
            continue
        identity = tuple(
            (
                row["observation_sha256"],
                row["observation"]["sim_step"],
                row["observation"]["previous_result"]["accepted"],
                row["observation"]["previous_result"]["executed_steps"],
                str(row["label"]) if row["positive_label"] else None,
            )
            for row in ep["records"]
            if row["source_event"] >= meta["cut"] - 3
        )
        if identity in seen:
            excluded[name] = (
                f"identical supervised trajectory and context: {seen[identity]}"
            )
            continue
        seen[identity] = name
        if meta["family"] == "reject" and meta["descent_actor"] != "model":
            ep["split"] = "auxiliary"
            auxiliary[name] = meta
            extra_episodes.append(ep)
            continue
        episodes.append(ep)
        keep[name] = meta
    save(
        J / "admission.json",
        dict(admitted=keep, teacher_descent_auxiliary=auxiliary, excluded=excluded),
    )
    assert all(
        any(m["family"] == f for m in keep.values()) for f in ("high", "reject")
    ), keep.keys()
    save(J / "dataset.json", dict(episodes=episodes))
    save(J / "auxiliary.json", dict(episodes=extra_episodes))
    from pathlib import Path

    with tarfile.open(J / "teacher-clips.tar.gz", "w:gz") as tar:
        for ep in episodes + extra_episodes:
            for row in ep["records"]:
                p = Path(row["observation_file"])
                for suffix in (".npz", "-request.json", ".json"):
                    f = p.with_name(p.stem + suffix)
                    tar.add(f, ep["id"] + "/" + f.name, recursive=False)
        for f in ("dataset.json", "admission.json", "auxiliary.json"):
            tar.add(J / f, f, recursive=False)


if __name__ == "__main__":
    main()
