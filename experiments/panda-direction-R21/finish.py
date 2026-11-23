"""Verify frozen comparisons, output digests and complete rollout status."""

from common import J, B, read, sha


def main():
    original = (J / "frozen-before.sha256").read_text().splitlines()
    after = []
    for line in original:
        h, n = line.split("  ", 1)
        h2 = sha(B / n)
        assert h2 == h, n
        after.append(f"{h2}  {n}")
    (J / "frozen-after.sha256").write_text("\n".join(after) + "\n")
    assert (J / "frozen-before.sha256").read_bytes() == (
        J / "frozen-after.sha256"
    ).read_bytes()
    assert sha(J / "trained.pt") == read(J / "training.json")["weights"]
    assert sha(J / "teacher-clips.tar.gz") == read(J / "clip-index.json")["archive_sha"]
    assert (J / "rollout-status.txt").read_text().strip() == "0"
    assert len(read(J / "results.json")) == 4 and len(read(J / "validation.json")) == 4
    raw = []
    for seed in read(J / "results.json"):
        d = J / ("R21-" + seed)
        paths = [
            d / "heads.jsonl",
            d / "retest/result.json",
            d / "retest/decisions/session.json",
        ]
        if (d / "gate.json").exists():
            paths.append(d / "gate.json")
        for p in paths:
            raw.append(f"{sha(p)}  {p.relative_to(B)}")
    (J / "raw.sha256").write_text("\n".join(raw) + "\n")
    compact = [
        "layouts.json",
        "archive-check.json",
        "pair-scores.json",
        "recipe.json",
        "admission.json",
        "dataset.json",
        "training.json",
        "clip-index.json",
        "results.json",
        "validation.json",
        "teacher-clips.tar.gz",
        "rollout-status.txt",
        "raw.sha256",
        "frozen-before.sha256",
        "frozen-after.sha256",
    ]
    names = (
        [p.name for p in sorted(J.glob("*.py"))] + ["run.sh", "collect.sh", "pipeline.sh"] + compact
    )
    (J / "delivery.sha256").write_text("".join(f"{sha(J / n)}  {n}\n" for n in names))


if __name__ == "__main__":
    main()
