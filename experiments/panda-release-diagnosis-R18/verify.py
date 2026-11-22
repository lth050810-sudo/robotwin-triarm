"""Check native replay, archived physical evidence and frozen inputs before packaging."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text())


def main():
    before = (ROOT / "frozen-before.sha256").read_text().splitlines()
    after = []
    for line in before:
        expected, path = line.split("  ", 1)
        actual = digest(BASE / path)
        assert actual == expected, path
        after.append(f"{actual}  {path}")
    (ROOT / "frozen-after.sha256").write_text("\n".join(after) + "\n")
    assert (ROOT / "frozen-after.sha256").read_bytes() == (
        ROOT / "frozen-before.sha256"
    ).read_bytes()
    windows = read(ROOT / "windows.json")
    blends = read(ROOT / "view-check.json")["pairs"]
    contrasts = read(ROOT / "contrasts.json")
    control = read(BASE / "panda-paired-R17/results.json")["2026112202"]
    intervention = read(BASE / "panda-release-R14/counterfactual.json")
    assert control["pair"]["e38_public_equal"] and control["pair"]["e38_physical_equal"]
    assert (
        intervention["event"] == 38
        and intervention["branch"]["accepted"]
        and intervention["branch"]["executed_steps"] == 100
    )
    assert control["R15"]["last_event"] == 52
    summary = read(ROOT / "summary.json")
    assert (
        len(windows) == len(summary["windows"]) == 38
        and len(blends) == len(contrasts) == 4
    )
    for n, ds in blends.items():
        assert set(ds) == set(contrasts[n]) and len(ds) == 34
        w = windows[n]
        for v in ["R15", "R17"]:
            base = w["frames"][-1]["scores"][v]
            for donor, d in ds.items():
                contact = d[v]["history_only"]
                assert (
                    contact["kind"] == base["kind"]
                    and contact["members"] == base["members"]
                )
                assert contact["release_move"] == base["release_minus_move"]
                assert contact["three_one"] == base["three_minus_one"]
                assert (
                    abs(
                        d[v]["rgb"]["release_move"]
                        - contrasts[n][donor][v]["rgb_only"][0]
                    )
                    < 0.0001
                )
        if w["split"] == "validation":
            assert w["decode"]["R17"]["predicted"] == {
                "error": "Release requires explicit support"
            }
            assert (
                w["decode"]["R17"]["one_arm"]["payload"]["requests"][0]["arm"]
                == "arm_0"
            )
    files = sorted(
        p
        for p in ROOT.iterdir()
        if p.suffix in {".py", ".jpg", ".json", ".sha256"}
        and p.name != "delivery.sha256"
    )
    (ROOT / "delivery.sha256").write_text(
        "".join(f"{digest(p)}  {p.name}\n" for p in files)
    )


if __name__ == "__main__":
    main()
