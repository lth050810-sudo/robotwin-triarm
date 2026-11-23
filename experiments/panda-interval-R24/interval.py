"""Build four real decision contexts per episode from the sealed teacher windows."""

import hashlib
import io
import json
import tarfile

import numpy as np
import torch

from common import B, check_layout, read

R21 = B / "panda-direction-R21"
R23 = B / "panda-near-supervision-R23"


def interval_batch(paired, net, identities):
    episodes = {e["id"]: e for e in read(R21 / "dataset.json")["episodes"]}
    audit = read(R23 / "audit.json")["teachers"]
    features, targets, evidence = [], [], {}
    with tarfile.open(R23 / "near-windows.tar.gz") as archive:
        pairs = json.load(archive.extractfile("pairs.json"))
        assert (
            len(identities)
            == len(pairs)
            == len({i["episode"] for i in identities})
            == 8
        )
        for identity in identities:
            name = identity["episode"]
            pair, ep = pairs[name], episodes[name]
            scene = read(R21 / name / "retest/decisions/session.json")["layout"]
            check_layout(scene)
            assert ep["split"] == "train" and pair["layout"] == scene["layout_id"]
            frames, xs, ys, entries = [], [], [], []
            previous = None
            for i, meta in enumerate(pair["frames"]):
                event = meta["event"]
                assert event == pair["near"] - 3 + i
                stem = f"{name}/decision-{event:06d}"
                raw = archive.extractfile(stem + ".npz").read()
                assert hashlib.sha256(raw).hexdigest() == meta["sha"]
                request = json.load(archive.extractfile(stem + "-request.json"))
                row = json.load(archive.extractfile(stem + ".json"))
                obs = request["observation"]
                assert (
                    obs == meta["observation"]
                    and obs["sim_step"] == row["observation_step"]
                )
                if previous is not None:
                    assert previous["end_step"] == obs["sim_step"]
                    for key in (
                        "accepted",
                        "executed_steps",
                        "reason",
                        "sim_step",
                        "safety_abort",
                    ):
                        assert previous["feedback"][key] == obs["previous_result"][key]
                previous = row
                frames.append(paired.frame(io.BytesIO(raw), obs))
                if event < pair["near"]:
                    continue
                source = ep["records"][event - pair["near"]]
                assert (
                    source["source_event"] == event
                    and source["observation_sha256"] == meta["sha"]
                )
                assert (
                    row["returned_accepted"] and row["feedback"]["executed_steps"] > 0
                )
                assert list(obs["contact"]["states"].values()) == ["HELD"] * 3
                action, label = row["payload"], source["label"]
                if event == pair["release"]:
                    assert action == pair["release_request"]
                    assert action["requests"] == [
                        dict(
                            arm="arm_0",
                            object="block_0",
                            op="begin_release",
                            support="table",
                        )
                    ]
                    expected = [6, 1, 1, 0, 0, 100]
                else:
                    assert action["kind"] == "move" and action["action_type"] == "qpos"
                    held = action["holding"]
                    assert [(r["arm"], r["object"]) for r in held] == [
                        (f"arm_{j}", f"block_{j}") for j in range(3)
                    ]
                    expected = [0, 7, *[int("support" in r) for r in held], 0]
                target = [
                    label["kind"],
                    sum((1 << j) * m for j, m in enumerate(label["members"])),
                    *label["support"],
                    label["duration"],
                ]
                assert target == expected
                xs.append(paired.context(net, frames[-3:]))
                ys.append(target)
                entries.append(
                    dict(
                        event=event,
                        window=[f["sha"] for f in pair["frames"][i - 2 : i + 1]],
                        target=target,
                        steps=row["feedback"]["executed_steps"],
                    )
                )
            assert (
                len(xs) == len(ys) == 4 and identity["sha"] == pair["frames"][-1]["sha"]
            )
            features.append(xs)
            targets.append(ys)
            evidence[name] = dict(
                near_gap_mm=pair["near_geometry"]["gap_mm"],
                decisions=entries,
                R23_middle_early=audit[name]["context_only"]["R23"]["kind"] == 6,
            )
    assert sum(e["R23_middle_early"] for e in evidence.values()) == 3
    return (
        torch.tensor(np.array(features), device="cuda"),
        torch.tensor(targets, device="cuda"),
        evidence,
    )
