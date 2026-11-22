"""Package the three pre-arrival observations, teacher tail and public receipts."""

import io
import tarfile
from pathlib import Path
import json
import hashlib
from common import J, read, sha


def main():
    data = read(J / "dataset.json")
    with tarfile.open(J / "teacher-clips.tar.gz", "x:gz") as tar:
        for ep in data["episodes"]:
            root = Path("clips") / ep["id"]
            for row in ep["records"]:
                p = Path(row["observation_file"])
                assert sha(p) == row["observation_sha256"]
                for src in (p, p.with_suffix(".json"), p.with_name(p.stem + "-request.json")):
                    tar.add(src, arcname=str(root / src.name), recursive=False)
                row["observation_file"] = str(root / p.name)
            tar.add(J / ep["id"] / "arrival.json", arcname=str(root / "arrival.json"))
        raw = json.dumps(data).encode()
        info = tarfile.TarInfo("dataset.json")
        info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))
        for name in ("admission.json", "recipe.json", "frozen-before.sha256"):
            tar.add(J / name, arcname=name)
    with tarfile.open(J / "teacher-clips.tar.gz", "r:gz") as t:
        for e in json.load(t.extractfile("dataset.json"))["episodes"]:
            for row in e["records"]:
                assert (
                    hashlib.sha256(t.extractfile(row["observation_file"]).read()).hexdigest()
                    == row["observation_sha256"]
                )
    (J / "clips.sha256").write_text(sha(J / "teacher-clips.tar.gz") + "  teacher-clips.tar.gz\n")


if __name__ == "__main__":
    main()
