"""Independently check archived demonstrations without access to the simulator or weights."""

import hashlib
import json
import sys
import tarfile
from pathlib import Path
import math


def inspect(tar, ep):
    name = ep["id"]

    def read(n):
        return json.load(tar.extractfile(name + "/" + n))

    scene = read("layout.json")
    meta = read("evidence.json")
    frames = read("physics.json")
    surface = scene["configuration"]["table_surface_z_m"]
    half = scene["configuration"]["cube_half_size_m"]
    stack = scene["stack_xy"]
    count = best = 0
    at = {}
    for i, f in enumerate(frames):
        assert i == 0 or f["step"] == frames[i - 1]["step"] + 1
        m = f["blue_pose"]
        v = f["blue_velocity"]
        gap = 1000 * (
            m[2][3] - sum(abs(a) * b for a, b in zip(m[2][:3], half)) - surface
        )
        xy = 1000 * math.dist((m[0][3], m[1][3]), stack)
        at[f["step"]] = (gap, xy)
        valid = (
            f["states"] == ["FREE", "HELD", "HELD"]
            and xy < 25
            and abs(gap) < 1
            and math.hypot(*v[:3]) < 0.005
            and math.hypot(*v[3:]) < 0.1
        )
        count = count + 1 if valid else 0
        best = max(best, count)
    assert best == meta["stable_steps"] and best >= 100
    cut = meta["event"]
    rows = {
        i: read(f"decision-{i:06}.json") for i in range(cut - 8, meta["last_event"] + 1)
    }
    assert all(
        rows[i]["end_step"] == rows[i + 1]["observation_step"]
        for i in range(cut - 8, meta["last_event"])
    )
    before = at[rows[cut - 1]["observation_step"]]
    gap, xy = at[rows[cut]["observation_step"]]
    assert -1 <= gap <= 0.3 and xy < 25
    assert (
        rows[cut - 1]["feedback"]["executed_steps"] > 0
        and rows[cut - 1]["returned_accepted"]
    )
    if ep["family"] == "ee":
        assert rows[cut - 1]["payload"]["action_type"] == "ee" and before[0] - gap >= 25
    else:
        assert (
            ep["family"] == "horizontal"
            and rows[cut - 1]["payload"]["action_type"] == "qpos"
            and before[1] - xy >= 30
        )
    for j, op in enumerate(["begin_release", "continue_release", "continue_release"]):
        row = rows[cut + j]
        assert row["returned_accepted"] and row["feedback"]["executed_steps"] == 100
        assert row["payload"] == dict(
            kind="contact",
            duration_steps=100,
            requests=[dict(arm="arm_0", op=op, object="block_0", support="table")],
        )
    assert [r["source_event"] for r in ep["records"]] == list(
        range(cut - 3, meta["last_event"] + 1)
    )
    for r in ep["records"]:
        assert (
            hashlib.sha256(tar.extractfile(r["observation_file"]).read()).hexdigest()
            == r["observation_sha256"]
        )
        assert r["positive_label"] == (cut - 1 <= r["source_event"] <= cut + 2)
    return dict(
        name=name,
        layout=scene["layout_id"],
        family=ep["family"],
        blue_stable_steps=best,
    )


def main():
    with tarfile.open(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).with_name("teacher-clips.tar.gz")
    ) as t:
        results = [
            inspect(t, ep)
            for ep in json.load(t.extractfile("dataset.json"))["episodes"]
        ]
    for family in ("ee", "horizontal"):
        assert len({r["layout"] for r in results if r["family"] == family}) >= 3
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
