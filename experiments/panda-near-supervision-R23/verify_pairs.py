"""Verify every portable observation, receipt, and the recorded per-episode pair alignment."""

import hashlib
import json
import tarfile
from pathlib import Path


def verify(path):
    with tarfile.open(path) as archive:

        def load(member):
            return json.load(archive.extractfile(member))

        pairs = load("pairs.json")
        assert len(pairs) == 8
        for name, p in pairs.items():
            anchors = p["near"], p["release"]
            fs = p["frames"]
            assert [f["event"] for f in fs] == list(
                range(anchors[0] - 3, anchors[1] + 1)
            )
            prev = None
            for f in fs:
                stem = name + "/decision-%06d" % f["event"]
                assert f["file"] == stem + ".npz"
                assert (
                    hashlib.sha256(archive.extractfile(f["file"]).read()).hexdigest()
                    == f["sha"]
                )
                row = load(stem + ".json")
                req = load(stem + "-request.json")
                assert (
                    f["step"]
                    == row["observation_step"]
                    == req["observation"]["sim_step"]
                )
                assert req["observation"] == f["observation"]
                if prev is not None:
                    assert prev["end_step"] == f["step"]
                    for k in ("accepted", "executed_steps", "sim_step", "safety_abort"):
                        assert (
                            prev["feedback"][k]
                            == f["observation"]["previous_result"][k]
                        )
                if f["event"] in anchors:
                    assert (
                        row["returned_accepted"]
                        and row["feedback"]["executed_steps"] > 0
                    )
                    assert (
                        list(f["observation"]["contact"]["states"].values())
                        == ["HELD"] * 3
                    )
                    assert (
                        row["payload"]
                        == p[
                            "near_request"
                            if f["event"] == anchors[0]
                            else "release_request"
                        ]
                    )
                prev = row
            assert p["near_request"]["action_type"] == "qpos" and [
                r["arm"] for r in p["near_request"]["holding"]
            ] == ["arm_0", "arm_1", "arm_2"]
            assert p["release_request"]["requests"] == [
                dict(arm="arm_0", object="block_0", support="table", op="begin_release")
            ]
            assert (
                p["stable_steps"] >= 100
                and 0.59 <= round(p["near_geometry"]["gap_mm"], 2) <= 0.95
            )
    return len(pairs)


if __name__ == "__main__":
    print(verify(Path(__file__).with_name("near-windows.tar.gz")), "verified pairs")
