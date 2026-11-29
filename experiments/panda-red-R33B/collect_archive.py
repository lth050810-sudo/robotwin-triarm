"""Archive every attempted decision and synchronized sensor record after collection finishes."""
import gzip
import hashlib
import json
import os
import tarfile
from io import BytesIO
from pathlib import Path

J=Path(__file__).resolve().parent
R32=J.parent/"panda-members-R32"


def read(p):
    return json.loads(p.read_text())


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def archive():
    protocol=read(J/"protocol.json")
    expected={(s,c) for s in protocol["training_layouts"] for c in ("xy","height")}
    passed=set()
    records=[]
    paths=[]
    for folder in sorted(J.glob("red-*-a*")):
        v=read(folder/"verdict.json")
        key=(v["seed"],v["category"])
        assert key in expected
        record=dict(folder=folder.name,seed=key[0],category=key[1],passed=v["passed"],
                    verdict_sha256=digest(folder/"verdict.json"))
        if v["passed"]:
            assert key not in passed
            passed.add(key)
            record.update(checkpoint=v["checkpoint"],first_release=v["first_release"],
                checkpoint_physics=v["checkpoint_physics"],release_physics=v["release_physics"],
                red_on_blue_stable_steps=v["red_on_blue_stable_steps"], n_labels=len(v["events"]))
        else:
            record["error"]=v["error"].splitlines()[-1]
        records.append(record)
        paths.extend(p for p in folder.rglob("*") if p.is_file())
    assert passed==expected, f"Outstanding {expected-passed}"
    paths.extend(p for p in J.glob("collect*") if p.is_file() and
                 p.suffix in (".sh",".py",".log"))
    paths.extend(p for p in (J/"collect_versions").glob("*.py"))
    paths.append(J/"protocol.json")
    bindings=J/"collection-bindings"
    bindings.mkdir(exist_ok=True)
    cases={r["seed"]:r for r in read(R32/"inventory.json") if r["name"].startswith("full-")}
    for seed in sorted(protocol["training_layouts"]):
        p=bindings/f"full-{seed}.json"
        p.write_bytes((J.parent/cases[seed]["folder"]/"binding.json").read_bytes())
        paths.append(p)
    content=sorted(set(paths))
    manifest=dict(format="red_corrective_demos_v1",seeds=protocol["training_layouts"],attempts=records,
        admitted=len(passed),failed=len(records)-len(passed),files={
            str(p.relative_to(J)): dict(bytes=p.stat().st_size,sha256=digest(p)) for p in content})
    index=J/"collection-index.json"
    index.write_text(json.dumps(manifest,indent=2)+"\n")
    raw=J/"collection-evidence.tgz"
    tmp=J/"collection-evidence.partial"
    with tarfile.open(tmp,"w:gz",compresslevel=1) as tar:
        for p in [index]+content:
            tar.add(p,arcname=str(p.relative_to(J)),recursive=False)
    tmp.replace(raw)
    # Independently read the compressed stream and check every archived byte.
    expected_files={**manifest["files"],index.name:dict(bytes=index.stat().st_size,sha256=digest(index))}
    with tarfile.open(raw,"r|gz") as tar:
        for record in tar:
            want=expected_files.pop(record.name)
            assert record.isfile() and record.size==want["bytes"]
            h=hashlib.sha256()
            with tar.extractfile(record) as stream:
                for block in iter(lambda:stream.read(1<<20),b""):
                    h.update(block)
            assert h.hexdigest()==want["sha256"]
    assert not expected_files
    details=dict(path=raw.name,bytes=raw.stat().st_size,sha256=digest(raw),
        index_sha256=digest(index),files=len(content)+1,admitted=len(passed),failed=len(records)-len(passed))
    (J/"collection-evidence.json").write_text(json.dumps(details,indent=2)+"\n")
    print(json.dumps(details),flush=True)


if __name__=="__main__":
    archive()
