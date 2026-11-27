"""Frozen forward passes only; compare the two cursor-200 support decisions."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

J=Path(__file__).resolve().parent
R=J.parent/"panda-members-R32"
sys.path.insert(0,str(R))
from ablate import Correction
from inventory import read

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def summary(t):
    a=np.asarray(t,dtype=float)
    return dict(n=len(a),min=float(a.min()),median=float(np.median(a)),max=float(a.max()))

@torch.inference_mode()
def audit():
    torch.set_num_threads(2)
    verify=read(R/"verification.json")
    archive=read(R/"heldout.json")
    assert sha(R/"heldout.json")==verify["predictions_sha"]
    cases=read(R/"inventory.json")
    rows,xyz,folders=[],[],{}
    for c in cases:
        name=c["name"]
        cache=R/"cache"/name
        for ext,digest in verify["paired_files"][name].items():
            assert sha(cache.with_suffix(ext))==digest
        meta=read(cache.with_suffix(".json"))
        rows.extend(meta["records"])
        with np.load(cache.with_suffix(".npz")) as f:
            xyz.append(f["xyz"])
        folders[name]=R/meta["folder"]/"decisions"
    x=torch.from_numpy(np.concatenate(xyz)).flatten(1,2)
    tensor=lambda key:torch.tensor([r[key] for r in rows],dtype=torch.float32)
    action,pending,member,base=map(tensor,("action","pending","m","s"))
    fixed=torch.cat([action/10,pending],1)
    out={}
    archive_map={g:{(v["source"],v["event"]):v for v in archive[g]} for g in ("C","D")}
    for name,event in [("blue-10",46),("full-2026111714",81)]:
        i,=[j for j,r in enumerate(rows) if (r["source"],r["event"])==(name,event)]
        r=rows[i]
        arm,seed=r["arm"],r["seed"]
        nets={}
        for group,width in [("C",8),("D",3)]:
            path=R/"folds"/f"{seed}-{group}.pt"
            assert sha(path)==verify["fold_weights"][str(path.relative_to(R))]
            model=Correction(width).eval()
            ck=torch.load(path,map_location="cpu",weights_only=True)
            if group=="C":
                mean,std=ck["mean"],ck["std"]
            model.load_state_dict(ck["model"])
            nets[group]=model
        cm=member+nets["C"]((x-mean)/std,torch.cat([fixed,torch.zeros(len(x),8)],1))
        inputs=torch.cat([fixed,cm/10],1)
        def correction(u):
            return nets["D"](torch.zeros(len(u),*x.shape[1:]),u)
        delta=correction(inputs)
        support=base+delta
        # Reproduce every out-of-fold score in both relevant folds.
        for j,a in enumerate(rows):
            if a["seed"]!=seed:continue
            key=a["source"],a["event"]
            np.testing.assert_allclose(cm[j],archive_map["C"][key]["member_scores"],atol=2e-5,rtol=0)
            np.testing.assert_allclose(support[j],archive_map["D"][key]["support_scores"],atol=2e-5,rtol=0)
        train=[j for j,a in enumerate(rows) if a["seed"]!=seed]
        peers=[j for j in train if rows[j]["arm"]==arm and rows[j]["phase"]=="p200"]
        assert all(torch.equal(pending[j],pending[i]) for j in peers)
        def substitutions(cols):
            u=inputs[i].repeat(len(peers),1)
            u[:,cols]=inputs[peers,cols]
            trial=correction(u)[:,arm]
            return dict(delta=summary(trial),target_crosses_zero=int((base[i,arm]+trial>0).sum()))
        d=folders[name]
        evidence=[]
        for t in range(event-2,event+1):
            stem=f"decision-{t:06}"
            obs=read(d/(stem+"-request.json"))["observation"]
            row=read(d/(stem+".json"))
            assert row["returned_accepted"]
            evidence.append(dict(event=t,states=obs["contact"]["states"],pending=obs["contact"]["pending"],
                                 gripper=obs["contact"]["gripper_targets"],feedback=obs["previous_result"],
                                 payload=row["payload"],step=obs["sim_step"]))
        assert evidence[-1]["pending"]==dict(kind="release",budget=300,cursor=200,arms=[f"arm_{arm}"])
        scores=cm[i].clone();scores[0]=-torch.inf
        top=scores.topk(2)
        train_base=base[peers,arm]
        out[name]=dict(event=event,fold=seed,arm=arm,history=evidence,action=action[i].tolist(),kind=int(action[i].argmax()),
                       members=cm[i].tolist(),top_masks=top.indices.tolist(),top_scores=top.values.tolist(),
                       c=base[i].tolist(),delta=delta[i].tolist(),d=support[i].tolist(),
                       peer_source_events=[[rows[j]["source"],rows[j]["event"]] for j in peers],
                       peer_base=summary(train_base),peer_base_nonpositive=int((train_base<=0).sum()),
                       peer_residual=summary(delta[peers,arm]),all_train_residual=summary(delta[train,arm]),
                       individual_action_swaps=[dict(class_index=k,observed=float(action[i,k]),
                                                     peers=summary(action[peers,k]),**substitutions(slice(k,k+1)))
                                                for k in range(8)],
                       swap_peer_action=substitutions(slice(0,8)),swap_peer_members=substitutions(slice(17,25)),
                       swap_both=substitutions(slice(None)),lookup=archive_map["D"][(name,event)]["pred"])
    return out

if __name__=="__main__":
    (J/"evidence.json").write_text(json.dumps(audit(),indent=2,allow_nan=False)+"\n")
