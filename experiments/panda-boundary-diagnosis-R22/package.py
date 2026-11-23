"""Export the diagnostics and each candidate's recovered observation, with checksums."""
from pathlib import Path
import hashlib
import json
import tarfile

HERE=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def main():
    names=["analyze.sh","windows.json","swaps.json","crosses.json","summary.json","candidates.json","method.json",
           "render-check.json","recovery-check.json","sensitivity.json","right-view.json","WINDOWS.md",
           "right-view-example.png","frozen-before.sha256","frozen-after.sha256"]
    names += [p.name for ext in ("*.py","*.jpg") for p in sorted(HERE.glob(ext))]
    cs=json.loads((HERE/"candidates.json").read_text())
    for key,meta in cs.items():
        root=meta["source"]
        for suffix in (".npz","-request.json"):
            names.append(f"{root}/decisions/decision-000038{suffix}")
    assert sha(HERE/"frozen-before.sha256")==sha(HERE/"frozen-after.sha256")
    (HERE/"delivery.sha256").write_text("".join(sha(HERE/n)+"  "+n+"\n" for n in names))
    with tarfile.open(HERE/"delivery.tgz","w:gz") as t:
        for n in names+["delivery.sha256"]:
            t.add(HERE/n,n,recursive=False)
    print(sha(HERE/"delivery.tgz"))

if __name__=="__main__":
    main()

