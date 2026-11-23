"""Recheck all clips from the portable archive, independent of simulator or torch."""

import json
import math
import sys
import tarfile

from common import B, J, save

sys.path.insert(0, str(B / "panda-teacher-release-R19"))
from verify_clips import inspect


def main():
    report = []
    with tarfile.open(J / "teacher-clips.tar.gz") as t:

        def read(name):
            return json.load(t.extractfile(name))

        for ep in read("dataset.json")["episodes"]:
            case = inspect(t, ep)
            key = ep["id"] + "/"
            m = read(key + "evidence.json")
            by_step = {f["step"]: f["blue_pose"] for f in read(key + "physics.json")}
            start, end = (by_step[s] for s in [m["precontext_steps"][-1], m["step"]])
            for k, field in enumerate(["dx_mm", "dy_mm"]):
                assert math.isclose(
                    1000 * (end[k][3] - start[k][3]), m[field], abs_tol=1e-7
                )
            assert m["dx_mm"] > 0 > m["dy_mm"] and m["xy_gain_mm"] >= 30
            pair = ep["records"][2:4]
            move = read(key + "decision-%06d.json" % pair[0]["source_event"])
            assert [(r["arm"], r["object"]) for r in move["payload"]["holding"]] == [
                (f"arm_{i}", f"block_{i}") for i in range(3)
            ]
            assert pair[0]["label"]["members"] == [True] * 3 and pair[1]["label"][
                "members"
            ] == [True, False, False]
            report.append(
                dict(
                    **case,
                    dx_mm=m["dx_mm"],
                    dy_mm=m["dy_mm"],
                    event=m["event"],
                    observations=len(ep["records"]),
                )
            )
    assert len({v["layout"] for v in report}) == 4
    save(J / "archive-check.json", report)


if __name__ == "__main__":
    main()
