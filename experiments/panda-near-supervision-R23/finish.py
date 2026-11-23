"""Verify the promotion, preserved controls and original safety-scored runs, then package evidence."""

import tarfile
from common import B, J, read, sha, save
from verify_pairs import verify


def main():
    assert verify(J / "near-windows.tar.gz") == 8
    assert sha(J / "trained.pt") == read(J / "training.json")["weights"]
    assert read(J / "supervision-control.json")["all_tensors_bitwise_equal"]
    assert (
        (J / "pipeline.status").read_text().strip()
        == (J / "rollout-status.txt").read_text().strip()
        == "0"
    )
    data = read(J / "results.json")
    assert list(data) == list(map(str, range(2026112201, 2026112205)))
    raw = []
    brief = {}
    for seed, case in data.items():
        root = J / ("R23-" + seed)
        d = root / "retest"
        summary = case["R23"]
        res = read(d / "result.json")
        assert res["source_unchanged"] and res["validation"]["passed"]
        assert summary["complete"] == res["passed"]
        for p in [
            root / "heads.jsonl",
            d / "result.json",
            d / "decisions/session.json",
        ] + ([root / "gate.json"] if summary["gate"] else []):
            raw.append(f"{sha(p)}  {p.relative_to(B)}")
        view = {}
        for ver in ("R19", "R21", "R23"):
            val = case[ver]
            dec = val["decisions"]
            last = dec[-1] if dec else {}
            focus = next((x for x in dec if x["event"] == 38), None)
            bad = case["missing_held_on_moves"][ver]
            view[ver] = dict(
                requests=val["requests"],
                predictions=val["predictions"],
                gate=val["gate"],
                terminal=val["terminal"],
                last_event=val["last_event"],
                last_reason=last.get("reason"),
                early=(val["counts"] or {}).get("early"),
                release_accepted=val.get("first_accepted"),
                blue_stable=val["blue_stable"],
                complete=val["complete"],
                move_predictions=sum(x["kind"] in (0, 1) for x in dec),
                omissions=bad,
                e38=focus,
                timing=val["timing"],
            )
        brief[seed] = dict(pair=case["pair"], versions=view)
    save(J / "overview.json", brief)
    (J / "raw.sha256").write_text("\n".join(raw) + "\n")
    after = []
    for line in (J / "frozen-before.sha256").read_text().splitlines():
        h, n = line.split("  ", 1)
        assert sha(B / n) == h, n
        after.append(line)
    (J / "frozen-after.sha256").write_text("\n".join(after) + "\n")
    assert (J / "frozen-before.sha256").read_bytes() == (
        J / "frozen-after.sha256"
    ).read_bytes()
    names = [p.name for p in sorted(J.glob("*.py"))] + [
        "run.sh",
        "layouts.json",
        "recipe.json",
        "near-windows.tar.gz",
        "pairs.json",
        "training.json",
        "audit.json",
        "context-check.json",
        "summary-train.json",
        "supervision-control.json",
        "results.json",
        "overview.json",
        "raw.sha256",
        "rollout-status.txt",
        "pipeline.status",
        "frozen-before.sha256",
        "frozen-after.sha256",
    ]
    (J / "delivery.sha256").write_text("".join(f"{sha(J / n)}  {n}\n" for n in names))
    with tarfile.open(J / "delivery.tgz", "w:gz") as tg:
        for n in names + ["delivery.sha256"]:
            tg.add(J / n, n, recursive=False)
    print(sha(J / "delivery.tgz"))


if __name__ == "__main__":
    main()
