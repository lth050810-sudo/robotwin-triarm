"""Condense comparisons after all independent runs and verify frozen provenance."""

import tarfile

from common import B, J, read, save, sha


def main():
    assert (J / "pipeline.status").read_text().strip() == "0"
    assert (J / "rollout-status.txt").read_text().strip() == "0"
    assert sha(J / "trained.pt") == read(J / "training.json")["weights"]
    verification = read(J / "verification.json")
    assert verification["zero_added_loss_reproduced_R23"] == 415
    data, audit = read(J / "results.json"), read(J / "audit.json")
    focused = {}
    for name, ep in audit["teachers"].items():
        if ep["context_only"]["R23"]["kind"] == 6:
            focused[name] = ep["context_only"]
    assert len(focused) == 3
    overview, raw = {}, []
    for seed, case in data.items():
        folder = J / ("R24-" + seed)
        d = folder / "retest"
        recorded = case["R24"]
        paths = [
            folder / "heads.jsonl",
            d / "result.json",
            d / "decisions/session.json",
        ]
        if recorded["gate"]:
            paths.append(folder / "gate.json")
        raw.extend(f"{sha(p)}  {p.relative_to(B)}" for p in paths)
        versions = {}
        for v in ("R21", "R23", "R24"):
            r = case[v]
            decisions = r["decisions"]
            versions[v] = dict(
                requests=r["requests"],
                predictions=r["predictions"],
                terminal=r["terminal"],
                last_event=r["last_event"],
                first_rejection=r["first_rejection"],
                release_accepted=r.get("first_accepted"),
                counts=r["counts"],
                blue_stable=r["blue_stable"],
                complete=r["complete"],
                home=r["home"],
                move_predictions=sum(e["kind"] in (0, 1) for e in decisions),
                omitted=case["missing_held_on_moves"][v],
                focus=[e for e in decisions if e["event"] in (37, 38, 39)],
            )
        overview[seed] = dict(prefix=case["pair"], versions=versions)
    assert len(overview) == 4
    save(J / "overview.json", dict(focus=focused, layouts=overview))
    (J / "raw.sha256").write_text("\n".join(raw) + "\n")
    before = J / "frozen-before.sha256"
    after = []
    for line in before.read_text().splitlines():
        h, path = line.split("  ", 1)
        actual = sha(B / path)
        assert h == actual, path
        after.append(f"{actual}  {path}")
    (J / "frozen-after.sha256").write_text("\n".join(after) + "\n")
    assert (J / "frozen-after.sha256").read_bytes() == before.read_bytes()
    names = sorted(
        [
            *J.glob("*.py"),
            *J.glob("*.json"),
            J / "run.sh",
            J / "pipeline.status",
            J / "rollout-status.txt",
            J / "raw.sha256",
            before,
            J / "frozen-after.sha256",
        ]
    )
    (J / "delivery.sha256").write_text("".join(f"{sha(p)}  {p.name}\n" for p in names))
    with tarfile.open(J / "delivery.tgz", "w:gz") as archive:
        for p in names + [J / "delivery.sha256"]:
            archive.add(p, p.name, recursive=False)
    print(sha(J / "delivery.tgz"))


if __name__ == "__main__":
    main()
