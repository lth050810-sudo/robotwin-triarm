"""Create a relocatable copy of the accepted training clips and their feedback."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
from protocol import J,read,sha

dataset=read(J/"dataset.json")
out=J/"teacher-clips.tar.gz"
def content(tar,name,value):
    data=json.dumps(value,ensure_ascii=False,separators=(",",":")).encode()
    info=tarfile.TarInfo(name)
    info.size=len(data)
    tar.addfile(info,io.BytesIO(data))

with tarfile.open(out,"x:gz") as tar:
    for ep in dataset["episodes"]:
        for row in ep["records"]:
            p=Path(row["observation_file"])
            assert sha(p)==row["observation_sha256"]
            rel=f"clips/{ep['id']}/{p.name}"
            tar.add(p,arcname=rel,recursive=False)
            decision=read(p.with_suffix(".json"))
            content(tar,rel[:-4]+".json",dict(payload=decision["payload"],feedback=decision["feedback"],
                    observation_step=decision["observation_step"],end_step=decision["end_step"]))
            row["observation_file"]=rel
    content(tar,"dataset.json",dataset)
    for fname in ("protocol.json","layouts.json","admission.json"):
        tar.add(J/fname,arcname=fname,recursive=False)
with tarfile.open(out,"r:gz") as tar:
    reopened=json.load(tar.extractfile("dataset.json"))
    for ep in reopened["episodes"]:
        for r in ep["records"]:
            assert hashlib.sha256(tar.extractfile(r["observation_file"]).read()).hexdigest()==r["observation_sha256"]
(J/"clips.sha256").write_text(f"{sha(out)}  {out.name}\n")
