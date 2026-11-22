"""Summarize every acquisition attempt, including partial preparations and refusals."""

import json
from common import J, read, save


def summarize(folder):
    run = folder / "retest"
    if not run.exists():
        run = folder
    result = run / "result.json"
    progress = run / "progress.jsonl"
    recent = [json.loads(line) for line in progress.read_text().splitlines()] if progress.exists() else []
    entry = dict(requests=len(recent))
    if (folder / "stopped-after-seal.json").exists():
        entry["administrative_stop"] = read(folder / "stopped-after-seal.json")
    if result.exists():
        r = read(result)
        entry.update(
            ended=True,
            error=(r["error"] or "").splitlines()[-1:],
            safety=r["terminal"].get("safety_abort"),
            timing=r["timing"]["passed"],
        )
    if (folder / "trials.json").exists():
        trials = read(folder / "trials.json")
        real = [
            t for t in trials if t["origin"] == "model" and t.get("accepted") and t["actual"]["xy_mm"] <= 25
        ]
        entry.update(
            model_moves=sum(t["origin"] == "model" for t in trials),
            setup_moves=sum(t["origin"] == "setup" for t in trials),
            closest_in_zone=min(real, key=lambda t: abs(t["actual"]["gap_mm"])) if real else None,
        )
    if (folder / "arrival.json").exists():
        entry["arrival"] = read(folder / "arrival.json")
    return entry


if __name__ == "__main__":
    prefixes = ("native-", "anchor-", "low-", "warm-", "clip-", "startup-", "target-")
    save(
        J / "collection-runs.json",
        {p.name: summarize(p) for p in sorted(J.iterdir()) if p.is_dir() and p.name.startswith(prefixes)},
    )
