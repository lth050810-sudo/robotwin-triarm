"""Freeze the held-out geometry and the single training recipe before evaluation."""
import hashlib
import json
from pathlib import Path
import sys

J=Path(__file__).resolve().parent
B=J.parent
A=B/"panda-history-20261120-R2/candidate"
sys.path.insert(0,str(A/"src/scripts"))
from panda_layout import make_layout, validate_manifest, _build, STARTS

def read(p):
    return json.loads(p.read_text())

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

if __name__=="__main__":
    trained=set()
    base=B/"panda-teacher20-20261117-9qr3up_n/data20/manifest.json"
    for dataset in (base,B/"panda-blue-correction-R10/dataset.json"):
        for e in read(dataset)["episodes"]:
            path=Path(e["records"][0]["observation_file"]).parent/"session.json"
            if dataset==base:
                root=(B/"panda-teacher-20261116-ekwkkru_-data-v3"
                      if e["id"].startswith("teacher-v3-") else base.parents[1]/"runs")
                path=root/e["id"]/"decisions/session.json"
            trained.add(read(path)["layout"]["layout_id"])
    # Development-import fixtures vary the target only; disjointness uses actual geometry.
    cases=[]
    for i,xy in enumerate(([.004,-.083],[-.004,-.077],None,None),1):
        seed=2026112200+i
        v=_build(seed,"development_import",STARTS,xy) if xy else make_layout(seed)
        assert v["layout_id"] not in trained
        cases.append(dict(episode_seed=seed,split="development",layout=v))
    assert len(set(r["layout"]["layout_id"] for r in cases))==len(cases)
    spec=dict(format="panda_layout_split_v1",cases=cases)
    validate_manifest(spec)
    with (J/"layouts.json").open("x") as f:json.dump(spec,f,indent=2)
    protocol=dict(training_cases=[["0",36],["16",43],["16",44]], old_layout_ids=sorted(trained),
                  held_out=[r["layout"]["layout_id"] for r in cases], layout_sha256=sha(J/"layouts.json"),
                  seed=42, steps=500, batch_original=8,batch_prior_corrections=4,batch_onpolicy=4,
                  discrete_lr=2e-5, diffusion_lr=5e-6, prefix="panda-handoff-R11/0-R8", first_autonomous_index=33,
                  request_budget=256, zero_step_limit=5, weights=read(B/"panda-penetration-R12/verified.json")["weights"])
    with (J/"protocol.json").open("x") as f:json.dump(protocol,f,indent=2)
