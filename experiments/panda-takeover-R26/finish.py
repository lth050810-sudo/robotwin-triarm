"""Publish compact matched-rollout and training evidence with portable teacher windows."""

import tarfile
import hashlib
import json
from common import B, J, read, save, sha


def main():
    assert (J / "rollout-status.txt").read_text().strip() == "0"
    admission = read(J / "admission.json")
    training = read(J / "training.json")
    assert read(J / "control-check.json")["all_identical"]
    assert set(read(J / "audit.json")["native_provenance"]) == set(
        admission["admitted"]
    )
    assert (
        sha(J / "trained.pt") == training["weights"]
        and sha(J / "dataset.json") == training["takeover_sha"]
    )
    data = read(J / "results.json")
    assert set(data) == {str(i) for i in range(2026112201, 2026112205)}
    summary = {}
    raw = []
    for seed, case in data.items():
        root = J / ("R26-" + seed)
        d = root / "retest"
        for p in [
            root / "heads.jsonl",
            d / "result.json",
            d / "decisions/session.json",
        ] + ([root / "gate.json"] if case["pair"]["gate"] else []):
            raw.append(f"{sha(p)}  {p.relative_to(B)}")
        versions = {}
        for v in ("R23", "R24", "R26"):
            r = case[v]
            decs = r["decisions"]
            versions[v] = dict(
                requests=r["requests"],
                predictions=r["predictions"],
                terminal=r["terminal"],
                last_event=r["last_event"],
                first_rejection=r["first_rejection"],
                counts=r["counts"],
                accepted_release=r.get("first_accepted"),
                stable=r["blue_stable"],
                home=r["home"],
                full=r["complete"],
                moves=sum(z["kind"] in (0, 1) for z in decs),
                omissions=case["missing_held_on_moves"][v],
                ready=[z["event"] for z in decs if z["ready"]],
                focus=[z for z in decs if z["event"] in (35, 37, 38)],
            )
        summary[seed] = dict(pair=case["pair"], versions=versions)
    for name in admission["admitted"]:
        for fn in [
            "heads.jsonl",
            "ledger.json",
            "handoff.json",
            "release.json",
            "retest/result.json",
        ]:
            p = J / name / fn
            raw.append(f"{sha(p)}  {p.relative_to(B)}")
        case = read(J / "cases.json")[name]
        source = B / case["source"]
        for p in (
            source / "retest/result.json",
            source / "retest/decisions/session.json",
            source / "retest/binding.json",
        ):
            raw.append(f"{sha(p)}  {p.relative_to(B)}")
        if case.get("arrival") is not None:
            for p in [
                source / "qpos.pt",
                source.parent / "control.npz",
                source / "heads.jsonl",
            ]:
                raw.append(f"{sha(p)}  {p.relative_to(B)}")
    (J / "raw.sha256").write_text("\n".join(raw) + "\n")
    with tarfile.open(J / "teacher-clips.tar.gz") as archive:
        manifest = json.load(archive.extractfile("dataset.json"))
        assert manifest == read(J / "dataset.json")
        auxiliary = json.load(archive.extractfile("auxiliary.json"))
        assert auxiliary == read(J / "auxiliary.json")
        for ep in manifest["episodes"] + auxiliary["episodes"]:
            for row in ep["records"]:
                stem = ep["id"] + "/decision-%06d" % row["source_event"]
                assert (
                    hashlib.sha256(
                        archive.extractfile(stem + ".npz").read()
                    ).hexdigest()
                    == row["observation_sha256"]
                )
                assert (
                    json.load(archive.extractfile(stem + "-request.json"))[
                        "observation"
                    ]
                    == row["observation"]
                )
                receipt = json.load(archive.extractfile(stem + ".json"))
                assert all(receipt[k] == row[k] for k in ("payload", "feedback"))
    save(J / "overview.json", summary)
    before = J / "frozen-before.sha256"
    after = []
    for line in before.read_text().splitlines():
        h, n = line.split("  ", 1)
        actual = sha(B / n)
        assert actual == h, n
        after.append(f"{actual}  {n}")
    (J / "frozen-after.sha256").write_text("\n".join(after) + "\n")
    assert (J / "frozen-after.sha256").read_bytes() == before.read_bytes()
    names = sorted(
        [
            *J.glob("*.py"),
            *J.glob("*.json"),
            J / "run.sh",
            J / "teacher-clips.tar.gz",
            J / "rollout-status.txt",
            J / "raw.sha256",
            before,
            J / "frozen-after.sha256",
        ]
    )
    manifest = J / "delivery.sha256"
    manifest.write_text("".join(f"{sha(p)}  {p.name}\n" for p in names))
    with tarfile.open(J / "delivery.tgz", "w:gz") as archive:
        for p in names + [manifest]:
            archive.add(p, p.name, recursive=False)
    print(sha(J / "delivery.tgz"))


if __name__ == "__main__":
    main()
