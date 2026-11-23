"""Export verified teacher windows with portable paths, public history and physical receipts."""

import copy
import io
import json
import tarfile
import sys
from pathlib import Path
from common import J, R, read, save, sha

sys.path.insert(0, str(R))
from evidence import stream


def main():
    ds = copy.deepcopy(read(J / "dataset.json"))
    admit = read(J / "admission.json")["admitted"]
    seen = set()

    def json_member(tar, name, value):
        buf = json.dumps(value, ensure_ascii=False).encode()
        info = tarfile.TarInfo(name)
        info.size = len(buf)
        tar.addfile(info, io.BytesIO(buf))

    with tarfile.open(J / "teacher-clips.tar.gz", "w:gz") as tar:
        for ep in ds["episodes"]:
            run = J / ep["id"]
            root = run / "retest/decisions"
            for row in ep["records"]:
                path = Path(row["observation_file"])
                assert sha(path) == row["observation_sha256"]
                dst = "observations/" + row["observation_sha256"] + ".npz"
                if dst not in seen:
                    tar.add(path, dst, recursive=False)
                    seen.add(dst)
                row["observation_file"] = dst
            cut = admit[ep["id"]]["event"]
            metric = admit[ep["id"]]
            for i in range(cut - 8, metric["last_event"] + 1):
                p = root / f"decision-{i:06}.json"
                tar.add(p, ep["id"] + "/" + p.name, recursive=False)
            frames = [
                dict(
                    step=f["step"],
                    states=f["states"],
                    blue_pose=f["poses"][0],
                    blue_velocity=f["velocities"][0],
                )
                for f in stream(
                    run / "retest",
                    metric["precontext_steps"][0],
                    metric["recorded_until"],
                )
            ]
            assert (
                frames[0]["step"] == metric["precontext_steps"][0]
                and frames[-1]["step"] == metric["recorded_until"]
            )
            json_member(tar, ep["id"] + "/physics.json", frames)
            json_member(
                tar, ep["id"] + "/layout.json", read(root / "session.json")["layout"]
            )
            json_member(tar, ep["id"] + "/evidence.json", metric)
        json_member(tar, "dataset.json", ds)
    with tarfile.open(J / "teacher-clips.tar.gz") as tar:
        import hashlib

        assert json.load(tar.extractfile("dataset.json")) == ds
        for ep in ds["episodes"]:
            for r in ep["records"]:
                assert (
                    hashlib.sha256(
                        tar.extractfile(r["observation_file"]).read()
                    ).hexdigest()
                    == r["observation_sha256"]
                )
    save(
        J / "clip-index.json",
        dict(
            episodes=len(ds["episodes"]),
            observations=len(seen),
            archive_sha=sha(J / "teacher-clips.tar.gz"),
        ),
    )


if __name__ == "__main__":
    main()
