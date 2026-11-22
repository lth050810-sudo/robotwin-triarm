"""Offline observability check using arm_0 wrist height. Never supplies a request."""

import functools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def wrist_z(folder, i):
    with np.load(folder / f"decisions/decision-{i:06}.npz") as frame:
        return float(frame["ee"][0, 2]) * 1000


@functools.lru_cache(None)
def reference(folder):
    for p in sorted((folder / "decisions").glob("decision-*-request.json")):
        c = json.loads(p.read_text())["observation"]["contact"]
        if c["states"]["arm_0"] == "HELD" and c["pending"] is None:
            return wrist_z(folder, int(p.name.split("-")[1]))
    raise ValueError(f"No completed pickup in {folder}")


def main():
    observations = json.loads((HERE / "inventory.json").read_text())
    samples = []
    for row in observations:
        folder = HERE.parent / row["folder"]
        dz = wrist_z(folder, row["event"]) - reference(folder)
        samples.append(
            dict(
                layout=row["layout"],
                folder=row["folder"],
                event=row["event"],
                dz=dz,
                gap=row["after"]["gap_mm"],
                in_zone=row["in_zone"],
            )
        )
    # The single calibration parameter is estimated on other training layouts.
    for layout in sorted(set(s["layout"] for s in samples)):
        calibration = float(np.median([s["gap"] - s["dz"] for s in samples if s["layout"] != layout]))
        for s in samples:
            if s["layout"] == layout:
                s["estimate"] = s["dz"] + calibration

    def stats(group):
        error = [abs(s["gap"] - s["estimate"]) for s in group]
        return dict(
            n=len(group),
            median_absolute_error_mm=float(np.median(error)),
            p90_absolute_error_mm=float(np.percentile(error, 90)),
        )

    zone = [s for s in samples if s["in_zone"]]
    near = [s for s in zone if -1 <= s["gap"] <= 3]
    within = lambda x: -1 <= x <= 0.3
    report = dict(
        all=stats(samples),
        near_table_in_zone=stats(near),
        within_zone=dict(
            n=len(zone),
            true_ready=sum(within(s["gap"]) for s in zone),
            true_positive=sum(within(s["gap"]) and within(s["estimate"]) for s in zone),
            false_positive=sum(not within(s["gap"]) and within(s["estimate"]) for s in zone),
        ),
    )
    (HERE / "public-height.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
