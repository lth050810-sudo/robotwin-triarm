"""Package public observations for a binary release-eligibility target only."""

import hashlib
import io
import json
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def main():
    archives = read(HERE / "inventory.json")
    live = read(HERE / "rollouts.json")
    rejected = {
        (f"{HERE.name}/{name}/retest", r["event"])
        for name, run in live.items()
        for r in run["refused"]
        if r["op"] == "begin_release"
        and str(r["reason"]).startswith("Release needs client approach: gap_m=")
    }
    candidates = archives + [r for run in live.values() for r in run["real_windows"]]
    chosen = [
        r
        for r in candidates
        if r["timing_passed"]
        and r["in_zone"]
        and r["after"]["gap_mm"] > 0.3
        and (r["horizontal_gain"] >= 30 or (r["folder"], r["event"]) in rejected)
    ]
    manifest = []
    seen = set()
    with tarfile.open(HERE / "negative-windows.tar.gz", "w:gz") as output:
        for record in chosen:
            i = record["event"]
            folder = HERE.parent / record["folder"] / "decisions"
            samples = []
            for j in range(i - 3, i + 1):
                tag = f"decision-{j:06}"
                p = folder / (tag + ".npz")
                obs = read(folder / (tag + "-request.json"))["observation"]
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                samples.append(
                    dict(event=j, public=obs, file="observations/" + digest + ".npz", sha256=digest)
                )
            fingerprint = tuple(s["sha256"] for s in samples)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            history = []
            for j in range(i - 8, i):
                r = read(folder / f"decision-{j:06}.json")
                history.append(dict(event=j, payload=r["payload"], feedback=r["feedback"]))
            key = f"sample-{len(manifest):04}"
            for j, s in enumerate(samples):
                s["file"] = key + "/" + s["file"]
                output.add(folder / f"decision-{i - 3 + j:06}.npz", arcname=s["file"], recursive=False)
            manifest.append(
                dict(
                    id=key,
                    source=record["folder"],
                    event=i,
                    layout=record["layout"],
                    public_window=samples,
                    previous_requests=history,
                    can_begin_blue_release=False,
                    executor_refused=(record["folder"], i) in rejected,
                    audit=dict(
                        before=record["before"],
                        after=record["after"],
                        horizontal_gain_mm=record["horizontal_gain"],
                    ),
                )
            )
        raw = json.dumps(manifest).encode()
        info = tarfile.TarInfo("samples.json")
        info.size = len(raw)
        output.addfile(info, io.BytesIO(raw))
    with tarfile.open(HERE / "negative-windows.tar.gz") as archive:
        for r in json.load(archive.extractfile("samples.json")):
            for s in r["public_window"]:
                assert hashlib.sha256(archive.extractfile(s["file"]).read()).hexdigest() == s["sha256"]
    index = [
        {k: v for k, v in r.items() if k not in ("public_window", "previous_requests")} for r in manifest
    ]
    (HERE / "negative-index.json").write_text(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
