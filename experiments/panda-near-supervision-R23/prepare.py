"""Bind near-table moves to their real preceding observations and same-teacher releases."""

import io
import json
import sys
import tarfile
from common import B, J, R, check_layout, geom, read, save, sha
import numpy as np

R21 = B / "panda-direction-R21"
sys.path.insert(0, str(R))
from evidence import rows, stream


def main():
    admission = read(R21 / "admission.json")["admitted"]
    episodes = read(R21 / "dataset.json")["episodes"]
    assert len(episodes) == len(admission) == 8
    result = {}
    with tarfile.open(J / "near-windows.tar.gz", "w:gz") as archive:
        for ep in episodes:
            name = ep["id"]
            assert ep["split"] == "train"
            m = admission[name]
            root = R21 / name / "retest"
            session = read(root / "decisions/session.json")
            check_layout(session["layout"])
            assert (
                session["label_source"] == "scripted_teacher"
                and m["stable_steps"] >= 100
            )
            cut = m["event"]
            near = cut - 3
            assert (
                ep["records"][0]["source_event"] == near
                and not ep["records"][0]["positive_label"]
            )
            rs = rows(root)
            saved = read(root / "result.json")["manifest"]["artifacts"]
            frames = []
            for j in range(near - 3, cut + 1):
                tag = f"decision-{j:06}"
                row = rs[j]
                assert (
                    row["index"] == j
                    and rs[j - 1]["end_step"] == row["observation_step"]
                )
                p = root / "decisions" / (tag + ".npz")
                for ext in (".npz", "-request.json", ".json"):
                    f = p.with_name(tag + ext)
                    assert sha(f) == saved[f.name]
                    archive.add(f, name + "/" + f.name, recursive=False)
                req = read(p.with_name(tag + "-request.json"))
                obs = req["observation"]
                assert obs["sim_step"] == row["observation_step"]
                assert (
                    obs["previous_result"]["executed_steps"]
                    == rs[j - 1]["feedback"]["executed_steps"]
                )
                frames.append(
                    dict(
                        event=j,
                        step=obs["sim_step"],
                        observation=obs,
                        file=str(p),
                        sha=sha(p),
                    )
                )
            for j in (near, cut):
                row = rs[j]
                assert (
                    row["returned_accepted"] and row["feedback"]["executed_steps"] > 0
                )
                assert (
                    list(
                        frames[j - near + 3]["observation"]["contact"][
                            "states"
                        ].values()
                    )
                    == ["HELD"] * 3
                )
            move = rs[near]["payload"]
            assert move["kind"] == "move" and move["action_type"] == "qpos"
            assert [(r["arm"], r["object"]) for r in move["holding"]] == [
                (f"arm_{i}", f"block_{i}") for i in range(3)
            ]
            assert rs[cut]["payload"] == dict(
                kind="contact",
                duration_steps=100,
                requests=[
                    dict(
                        op="begin_release",
                        arm="arm_0",
                        object="block_0",
                        support="table",
                    )
                ],
            )
            assert ep["records"][0]["observation_sha256"] == frames[3]["sha"]
            assert ep["records"][3]["observation_sha256"] == frames[-1]["sha"]
            steps = [rs[j]["observation_step"] for j in (near, cut)]
            geos = {
                f["step"]: geom(np.array(f["poses"][0]), session["layout"])
                for f in stream(root, *steps)
                if f["step"] in steps
            }
            assert 0.59 <= round(geos[steps[0]]["gap_mm"], 2) <= 0.95
            assert -1 <= geos[steps[1]]["gap_mm"] <= 0.3
            result[name] = dict(
                layout=m["scene"],
                near=near,
                release=cut,
                frames=frames,
                near_geometry=geos[steps[0]],
                release_geometry=geos[steps[1]],
                near_label=ep["records"][0]["label"],
                stable_steps=m["stable_steps"],
                near_request=move,
                release_request=rs[cut]["payload"],
            )
        portable = {
            name: {
                **v,
                "frames": [
                    {**f, "file": name + f"/decision-{f['event']:06}.npz"}
                    for f in v["frames"]
                ],
            }
            for name, v in result.items()
        }
        payload = json.dumps(portable).encode()
        entry = tarfile.TarInfo("pairs.json")
        entry.size = len(payload)
        archive.addfile(entry, io.BytesIO(payload))
    save(J / "pairs.json", result)


def near_tensors(paired, net, order):
    import torch

    data = read(J / "pairs.json")
    x, y = [], []
    for identity in order:
        pair = data[identity["episode"]]
        assert pair["frames"][-1]["sha"] == identity["sha"]
        causal = pair["frames"][1:4]
        assert [f["event"] for f in causal] == list(
            range(pair["near"] - 2, pair["near"] + 1)
        )
        fs = []
        for f in causal:
            from pathlib import Path

            p = Path(f["file"])
            assert sha(p) == f["sha"]
            fs.append(paired.frame(p, f["observation"]))
        x.append(paired.context(net, fs))
        lab = pair["near_label"]
        assert lab["kind"] == 0 and lab["members"] == [True] * 3
        support = [
            bool(
                any(
                    r["arm"] == f"arm_{i}" and "support" in r
                    for r in pair["near_request"]["holding"]
                )
            )
            for i in range(3)
        ]
        assert lab["support"] == support
        y.append([0, 7, *support, lab["duration"]])
    return torch.tensor(np.stack(x), device="cuda"), torch.tensor(y, device="cuda")


if __name__ == "__main__":
    main()
