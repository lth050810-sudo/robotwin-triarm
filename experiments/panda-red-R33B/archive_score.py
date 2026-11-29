"""Frozen same-state probes. Run only after fitting; no simulation or parameter updates."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "panda-public-R33A-TF"
sys.path.insert(0, str(BASE))
from heads import network, pending_history, predict
from public_features import feature
sys.path.insert(0, str(ROOT / "panda-continue-R31"))
from readout import apply

def read(path):
    return json.loads(path.read_text())

def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def observation(run, event):
    folder = run/"retest"/"decisions"
    current = folder/f"decision-{event:06}-request.json"
    if current.exists():
        obs = read(current)["observation"]
        return obs["contact"], obs["previous_result"]
    receipt = read(folder/f"decision-{event-1:06}.json")["feedback"]
    pred = read(run/"retest"/f"prediction-{event:06}.json")
    assert receipt["sim_step"] == pred["observation_step"]
    return receipt["policy_contact"], receipt

def packet(scores, contact, fb, history, heads):
    k = int(np.argmax(scores))
    features = torch.from_numpy(feature(k,contact,fb)[None])
    p, = predict(*heads,features,torch.tensor([history]))
    return p

def score(group):
    from fit_model import load_model, predict_delta
    weight=HERE/"weights"/group/"all.pt"
    model=load_model(weight)
    red=network(27,8).eval()
    support=network(43,3).eval()
    state=torch.load(BASE/"weights/combined/all.pt",map_location="cpu",weights_only=True)
    red.load_state_dict(state["member"])
    support.load_state_dict(state["support"])
    frozen=(red,support)
    r31=ROOT/"panda-continue-R31"
    params=read(r31/"readout.json")
    requests = [(BASE/"combined-2026112201",[37]),
                (BASE/"combined-2026112202",[37,38,39,40,41,52,53,62,64,69,74,75,76]),
                (r31/"R31-2026112202",[64])]
    records={}
    for run,events in requests:
        logits=lines(run/"heads.jsonl")
        residual={row["event"]:row for row in lines(run/"residual.jsonl")}
        legacy={row["event"]:row for row in lines(run/"continue.jsonl")} if run.parent==r31 else {}
        for i in events:
            tag=f"{run.name}:e{i}"
            c,fb=observation(run,i)
            prev,_=observation(run,i-1)
            history=pending_history(prev["pending"])
            pre=np.array(legacy[i]["r30"] if legacy else residual[i]["scores"],dtype=np.float32)
            f=np.load(run/"grids"/f"{i}.feedback.npy",allow_pickle=False)
            def final(s):
                return apply(s,f,np.asarray(params["weights"]),params["bias"])
            original=final(pre)
            assert np.array_equal(original,logits[i]["selection_logits"])
            orig=packet(original,c,fb,history,frozen)
            if run.parent==BASE:
                old=read(run/"retest"/f"prediction-{i:06}.json")["prediction"]
                assert orig["pred"]==[old["kind"],sum((1<<j) for j,v in enumerate(old["members"]) if v),
                                      sum((1<<j) for j,v in enumerate(old["support"]) if v)]
            active = [c["states"][f"arm_{j}"] for j in range(3)]==["FREE","HELD","HELD"] and c["pending"] is None and prev["pending"] is None
            delta=0.
            if active:
                grids=np.stack([np.load(run/"grids"/f"{j}.npy",allow_pickle=False) for j in range(i-2,i+1)])
                delta=float(predict_delta(model,grids[None])[0])
            corrected=pre.copy()
            corrected[6]+=delta
            scores=final(corrected)
            new=packet(scores,c,fb,history,frozen)
            if not active:
                assert np.array_equal(scores,original) and orig==new
            records[tag]=dict(original=orig,corrected=new,active=active,delta=delta,action_before=original.tolist(),
                              action_after=scores.tolist(),pending=c["pending"],previous_pending=prev["pending"])
    unchanged={k:r["original"]==r["corrected"] for k,r in records.items()
               if k.split(":")[1] in ("e37","e38","e39","e40","e41")}
    negatives={str(i):records[f"combined-2026112202:e{i}"]["corrected"]["pred"] for i in (62,69)}
    gate=all(unchanged.values()) and all(k in (0,1) and m==6 for k,m,_ in negatives.values())
    return dict(weight_sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),group=group,unchanged=unchanged,
                negatives=negatives,archive_pass=gate,events=records)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=["group1","group2"])
    group=p.parse_args().group
    result=score(group)
    (HERE/f"archive-{group}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(group,result["unchanged"],result["negatives"],result["archive_pass"])
