"""Reduce paired frozen readouts, preserving the unit of observation and comparison."""

from collections import Counter
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def counts(xs):
    return dict(Counter(xs))


def triple(x):
    return [min(x), median(x), max(x)]


def summary(w):
    frames = w["frames"]
    a, b, c = [f["blue_geometry"] for f in frames]
    return dict(
        event=w["event"],
        group=w["split"],
        xy=[f["blue_geometry"]["xy_mm"] for f in frames],
        gap=[f["blue_geometry"]["gap_mm"] for f in frames],
        toward_xy_last=b["xy_mm"] - c["xy_mm"],
        down_last=b["gap_mm"] - c["gap_mm"],
        wrist_z_mm=[1000 * f["robot"]["left_ee_position_m"][2] for f in frames],
        last3=[
            (r["kind"], r["members"], r["accepted"], r["steps"])
            for r in w["history"][-3:]
        ],
        previous_steps=[f["public"]["feedback"]["executed_steps"] for f in frames],
        sim_time=[f["public"]["time"] for f in frames],
        **{
            v: dict(
                release_move=[f["scores"][v]["release_minus_move"] for f in frames],
                three_one=[f["scores"][v]["three_minus_one"] for f in frames],
                kind=[f["scores"][v]["kind"] for f in frames],
            )
            for v in ["R15", "R17"]
        },
    )


def cohort(group):
    return dict(
        n=len(group),
        last_op=counts(w["history"][-1]["kind"] for w in group),
        last_refused=sum(not w["history"][-1]["accepted"] for w in group),
        last_move_three=sum(
            w["history"][-1]["kind"].startswith("move")
            and all(w["history"][-1]["members"])
            for w in group
        ),
        previous_reported_gap=sum(
            bool(
                w["frames"][-1]["public"]["feedback"].get("reason")
                and w["frames"][-1]["public"]["feedback"]["reason"].get("gap_m")
            )
            for w in group
        ),
        all_held=sum(
            all(v == "HELD" for v in w["frames"][-1]["public"]["states"].values())
            for w in group
        ),
        down_last_mm=triple([summary(w)["down_last"] for w in group]),
        toward_xy_last_mm=triple([summary(w)["toward_xy_last"] for w in group]),
        previous_steps=triple(
            [w["frames"][-1]["public"]["feedback"]["executed_steps"] for w in group]
        ),
        R17_selected_release=sum(
            w["frames"][-1]["scores"]["R17"]["kind"] == 6 for w in group
        ),
        **{
            v + "_release_move": triple(
                [w["frames"][-1]["scores"][v]["release_minus_move"] for w in group]
            )
            for v in ["R15", "R17"]
        },
    )


def aggregate(rows):
    out = {}
    for v in ["R15", "R17"]:
        ds = [r[v] for r in rows]
        stats = {}
        for key in ("shapley", "subgroup_delta"):
            stats[key] = {
                group: [triple([d[key][group][m] for d in ds]) for m in (0, 1)]
                for group in ds[0][key]
            }
        for key in ("past_only", "current_only", "rgb_only", "low_only"):
            stats[key] = dict(
                release_beats_move=sum(d[key][0] > 0 for d in ds),
                one_beats_three=sum(d[key][1] < 0 for d in ds),
            )
        stats["history_choice"] = counts(str(d["history_only"]["kind"]) for d in ds)
        out[v] = stats
    return out


def main():
    windows = json.loads((HERE / "windows.json").read_text())
    cuts = json.loads((HERE / "contrasts.json").read_text())
    groups = dict(
        all=[n for n, w in windows.items() if w["split"].startswith("train")],
        immediate=[n for n, w in windows.items() if w["split"] == "train3"],
    )
    assert len(groups["all"]) == 34 and len(groups["immediate"]) == 6
    out = dict(
        cohorts={k: cohort([windows[n] for n in ids]) for k, ids in groups.items()},
        windows={n: summary(w) for n, w in windows.items()},
        comparisons={
            n: {k: aggregate([rows[d] for d in ids]) for k, ids in groups.items()}
            for n, rows in cuts.items()
        },
    )
    (HERE / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
