"""Check provenance, archived head scores and independent invariants before packaging."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile

J = Path(__file__).resolve().parent
B = J.parent


def read(p):
    return json.loads(p.read_text())


def sha(p):
    digest = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    w = read(J / "windows.json")
    checks = read(J / "checks.json")
    swaps = read(J / "swaps.json")
    diffs = read(J / "comparisons.json")
    sets = read(J / "camera-sets.json")
    assert len(checks["teachers"]) == 8 and swaps.keys() == sets.keys() == diffs.keys()
    verified = set()
    max_error = 0
    expected = None
    for group, events in w.items():
        first = next(iter(events.values()))
        folder = B / first["frame_source"]
        manifest = read(folder / "result.json")["manifest"]["artifacts"]
        for value in events.values():
            err = value["online_errors"]
            if err is not None:
                max_error = max(max_error, *err.values())
            for f in value["window"]:
                name = f"decision-{f['event']:06}"
                for suffix in ("-request.json", ".npz"):
                    path = folder / "decisions" / (name + suffix)
                    if path not in verified:
                        assert sha(path) == manifest[path.name]
                        verified.add(path)
            named = [x["event"] for x in value["history"]]
            assert named == list(range(value["event"] - 8, value["event"]))
    assert max_error < 0.00015
    for case, query in swaps.items():
        assert len(query) == 32 and query.keys() == diffs[case].keys()
        for key, versions in query.items():
            ep, off = key.split("/")
            t = checks["teachers"][ep] + int(off)
            target = w[ep][str(t)]["scores"]
            for v, vs in versions.items():
                dest = vs["entire_donor"]
                p = target[v]
                mask = sum(1 << j for j, b in enumerate(p["members"]) if b)
                assert dest[:2] == [p["kind"], mask]
                assert vs["original"][2:] == vs["history"][2:]
        probe = sets[case]
        for key, out in probe["subsets"].items():
            assert len(out) == 8
            if key.count("+") == 3:
                for ep, row in out.items():
                    typ = (
                        "rgb-current"
                        if probe["frames"] == "current"
                        else "rgb-previous"
                    )
                    assert (
                        row[:2]
                        == query[f"{ep}/{probe['teacher_offset']}"]["R24"][typ][:2]
                    )
    summary = {}
    for case, measures in swaps.items():
        grouped = {}
        for off in range(-3, 1):
            rows = [
                values["R24"]
                for key, values in measures.items()
                if int(key.split("/")[1]) == off
            ]
            grouped[off] = {}
            for group in rows[0]:
                grouped[off][group] = dict(
                    Counter(f"{r[group][0]}/{r[group][1]}" for r in rows)
                )
        summary[case] = grouped
    result = dict(
        native_log_max_abs_error=max_error,
        verified_input_files=len(verified),
        teacher_comparisons=sum(len(v) for v in swaps.values()),
        R24_prediction_counts=summary,
    )
    (J / "verification.json").write_text(json.dumps(result, indent=2))
    before = J / "frozen-before.sha256"
    after = []
    for line in before.read_text().splitlines():
        expected, name = line.split("  ", 1)
        actual = sha(B / name)
        assert actual == expected, name
        after.append(f"{actual}  {name}")
    (J / "frozen-after.sha256").write_text("\n".join(after) + "\n")
    assert (J / "frozen-after.sha256").read_bytes() == before.read_bytes()
    products = sorted(
        [
            *J.glob("*.py"),
            *J.glob("*.json"),
            *J.glob("*.jpg"),
            J / "WINDOWS.md",
            before,
            J / "frozen-after.sha256",
        ]
    )
    manifest = J / "delivery.sha256"
    manifest.write_text("".join(f"{sha(p)}  {p.name}\n" for p in products))
    with tarfile.open(J / "delivery.tgz", "w:gz") as archive:
        for p in products + [manifest]:
            archive.add(p, p.name, recursive=False)
    print(sha(J / "delivery.tgz"))


if __name__ == "__main__":
    main()
