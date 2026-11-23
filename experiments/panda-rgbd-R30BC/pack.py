"""Make one portable evidence bundle per admitted pair plus a reproducible scoring bundle."""
from pathlib import Path
import json
import tarfile
from verify import sha
J=Path(__file__).resolve().parent

def pack():
    meta=json.loads((J/"dataset.json").read_text())
    dst=J/"bundles"
    dst.mkdir(exist_ok=True)
    checks={}
    for item in meta:
        folder=J/item["folder"]
        mov,rel=item["events"]
        files=[folder/"verdict.json",folder/"stable-evidence.json.gz",folder/"decisions/session.json"]
        for i in range(mov-8,rel+1):
            stem=folder/"decisions"/f"decision-{i:06}"
            files.append(stem.with_suffix(".json"))
            if i>=mov-3:
                files.extend([stem.with_suffix(".npz"),stem.with_name(stem.name+"-request.json")])
            if i>=mov-2:
                files.extend([folder/f"frame-{i}.npz",folder/f"empty-{i}.npz"])
        name=folder.name+".tgz"
        with tarfile.open(dst/name,"w:gz",compresslevel=1) as tar:
            for file in files:
                tar.add(file,arcname=file.relative_to(J),recursive=False)
        checks["bundles/"+name]=sha(dst/name)
    (J/"bundles.sha256").write_text("".join(f"{v}  {k}\n" for k,v in checks.items()))
    with tarfile.open(J/"scoring.tgz","w:gz") as tar:
        for name in ["xyz-grid.npy","frozen-head.npz","r26.npz"]:
            tar.add(J/name,arcname=name,recursive=False)
    print(len(meta),sum(f.stat().st_size for f in dst.glob("*.tgz")))

if __name__=="__main__":
    pack()
