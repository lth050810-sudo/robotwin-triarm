"""Recheck the frozen controls and produce a checksum list for the compact deliverable."""


from common import B, J, R, read, sha


def main():
    before=(J/"frozen-before.sha256").read_text().splitlines()
    after=[]
    for line in before:
        expected,name=line.split("  ",1)
        actual=sha(B/name)
        assert expected==actual, name
        after.append(f"{actual}  {name}")
    (J/"frozen-after.sha256").write_text("\n".join(after)+"\n")
    assert (J/"frozen-before.sha256").read_bytes()==(J/"frozen-after.sha256").read_bytes()
    assert (J/"rollout-status.txt").read_text().strip()=="0"
    raw=[]
    for c in read(R/"layouts.json")["cases"]:
        seed=c["episode_seed"]
        for version,parent in [("R15",B/"panda-arrival-R15"),("R17",J)]:
            run=parent/f"{version}-{seed}"
            paths=[run/"heads.jsonl",run/"retest/result.json",run/"retest/decisions/session.json"]
            if (run/"gate.json").exists():
                paths.append(run/"gate.json")
            for p in paths:
                raw.append(f"{sha(p)}  {p.relative_to(B)}")
    (J/"raw-evidence.sha256").write_text("\n".join(raw)+"\n")
    assert sha(J/"trained.pt")==read(J/"training.json")["weights"]
    names=["common.py","train.py","run.sh","evaluate.py","score.py","same_frame.py","audit_examples.py",
           "verify.py","recipe.json","layouts.json","results.json","training.json","same-frame.json",
           "example-audit.json","frozen-before.sha256","frozen-after.sha256","raw-evidence.sha256","rollout-status.txt"]
    (J/"delivery.sha256").write_text("".join(f"{sha(J/name)}  {name}\n" for name in names))


if __name__=="__main__":
    main()
