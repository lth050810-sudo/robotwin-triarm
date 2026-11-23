"""Verify the native replay and summarize real frames separately from latent interventions."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean
import hashlib

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def read(name):
    return json.loads((HERE / name).read_text())


def write(name, data):
    (HERE / name).write_text(json.dumps(data, indent=2))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize(scores):
    return dict(
        kinds=dict(Counter(r["kind"] for r in scores)),
        release=sum(r["kind"] == "begin_release" for r in scores),
        single=sum(r["members"] == [True, False, False] for r in scores),
        triple=sum(r["members"] == [True] * 3 for r in scores),
        move_all=sum(
            r["kind"] in ("move_qpos", "move_ee") and all(r["members"]) for r in scores
        ),
        blue_release=sum(
            r["kind"] == "begin_release"
            and r["members"] == r["support"] == [True, False, False]
            and r["ticks"] == 100
            for r in scores
        ),
        mean_release_q=mean(r["release_q"] for r in scores),
        mean_three_one=mean(r["three_one"] for r in scores),
    )


def main():
    w = read("windows.json")
    swaps = read("swaps.json")
    teacher = {k: v for k, v in w.items() if v["native"] is None}
    manifest = json.loads((BASE / "panda-direction-R21/dataset.json").read_text())
    episodes = {e["id"]: e["records"] for e in manifest["episodes"]}
    original = json.loads((BASE / "panda-direction-R21/pair-scores.json").read_text())
    assert teacher.keys() == episodes.keys() and len(teacher) == 8
    per_frame = {}
    for k, c in teacher.items():
        for i, (f, label) in enumerate(zip(c["frames"], episodes[k], strict=True)):
            assert (
                f["event"] == label["source_event"]
                and f["file_sha"] == label["observation_sha256"]
            )
            assert label["positive_label"] == (2 <= i <= 5)
            if i in (2, 3):
                for v, s in f["scores"].items():
                    o = original[k]["move" if i == 2 else "release"][v]
                    assert (
                        s["kind"],
                        s["members"],
                        s["support"],
                        s["ticks"],
                        s["release_minus_move"],
                        s["three_minus_one"],
                    ) == (
                        o["kind"],
                        o["members"],
                        o["support"],
                        o["ticks"],
                        o["release_minus_move"],
                        o["three_minus_one"],
                    )
        per_frame[k] = [
            dict(
                offset=i - 3,
                index=f["event"],
                supervised=episodes[k][i]["positive_label"],
                gap_mm=f["geometry"]["gap_mm"],
                xy_mm=f["geometry"]["xy_mm"],
                teacher=f["actual"]["kind"],
                r19=f["scores"]["R19"]["kind"],
                r21=f["scores"]["R21"]["kind"],
            )
            for i, f in enumerate(c["frames"])
        ]
    zero = max(
        v
        for c in w.values()
        if c["native"]
        for f in c["frames"]
        if f["frame_source"] == "archive"
        for v in f["online_max_error"].values()
    )
    cases = {}
    for target in ("2201-R21", "2202-R21"):
        cases[target] = {}
        for offset in (-3, -1, 0):
            pool = [swaps[f"{target}__{k}__{offset}"] for k in teacher]
            cases[target][str(offset)] = {
                v: {
                    side: {
                        part: summarize([r[v][side][part] for r in pool])
                        for part in pool[0][v][side]
                    }
                    for side in ("to_teacher", "to_rollout")
                }
                for v in ("R19", "R21")
            }
    cap = read("capture/result.json")
    assert cap["error"] is None and cap["source_unchanged"] and cap["timing"]["passed"]
    assert cap["manifest"]["decisions"] == 38 and cap["validation"]["passed"]
    assert w["2201-R21"]["frames"][-1]["actual"] is None
    for k in ("2201-R21", "2202-R21"):
        for i, f in enumerate(w[k]["frames"][:4]):
            control = w[k.replace("R21", "R19")]["frames"][i]
            assert (f["public_hash"] == control["public_hash"]) == (
                i < 3 or k.startswith("2202")
            )
    write(
        "summary.json",
        dict(
            archive_online_max_error=zero,
            recovered_online_errors=w["2201-R21"]["frames"][-1]["online_max_error"],
            capture_decisions=38,
            verified_training_windows=8,
            teacher_frames=per_frame,
            swaps=cases,
        ),
    )
    after = []
    for line in (HERE / "frozen-before.sha256").read_text().splitlines():
        h, n = line.split("  ", 1)
        assert digest(BASE / n) == h, n
        after.append(line)
    (HERE / "frozen-after.sha256").write_text("\n".join(after) + "\n")


if __name__ == "__main__":
    main()
