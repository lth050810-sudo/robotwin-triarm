"""Layout-held-out audit of continuation and the frozen remaining fields on real observations."""
import hashlib,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

J=Path(__file__).resolve().parent
B=J.parent
C=B/"panda-rgbd-R30BC"
D=B/"panda-rgbd-R30D"
sys.path.insert(0,str(B/"panda-depth-pilot-R30"))
from readout import features,apply,NAMES
from clean_baseline import clean,prior,heads,encode_observation
from policy.robofactory_dp_panda.codec import decode_payload

read=prior.read

def save(name,value):
    (J/name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")

def obs_at(d,i):
    return read(d/f"decision-{i:06}-request.json")["observation"]

@torch.inference_mode()
def fixed_fields(net,d,idx):
    fs=[]
    for t in range(idx-2,idx+1):
        o=clean(obs_at(d,t))
        with np.load(d/f"decision-{t:06}.npz") as a:
            raw=dict(o,images={c:a[c] for c in heads.CAMERAS},state=a["state"],control_target=a["control_target"],ee=a["ee"])
            fs.append(encode_observation(raw,True,"matrix6d"))
    x={k:torch.from_numpy(np.stack([f[k] for f in fs])).cuda() for k in fs[0]}
    assert not x["low"][:,-3].count_nonzero().item()
    x["low"]=(x["low"]-net.low_center)/net.low_scale
    z=net.encoder(x)
    h=net.context(z.reshape(1,-1))
    _,m,s,t,*_=net.heads(h)
    member=net.decode_members(m[0,2],7)
    support=(s[0,2]>0)&member
    ticks=int(t[0,2].argmax())+1
    pred=dict(kind=7,members=member.cpu().numpy(),support=support.cpu().numpy(),duration=ticks)
    try:
        payload=decode_payload(pred,raw)
        error=None
    except ValueError as exc:
        payload=None
        error=str(exc)
    return dict(member_logits=m[0,2].tolist(),support_logits=s[0,2].tolist(),members=member.tolist(),
                support=support.tolist(),ticks=ticks,payload=payload,decode_error=error)

def collect():
    meta=read(C/"dataset.json")
    orig=read(B/"panda-adjacent-R28/pairs.json")["admitted"]
    path=B/"panda-takeover-R26/trained.pt"
    assert prior.sha(path)==read(B/"panda-takeover-R26/training.json")["weights"]
    net=prior.load_checkpoint(path,"cuda")[0].eval()
    rows=[]
    for pair in meta:
        source=pair["idx"]; beg=pair["events"][1]
        assert pair["source"]==orig[source]["name"]
        for version,folder in [("fresh",C/pair["folder"]),("old",B/orig[source]["folder"])]:
            d=folder/"decisions"
            assert read(d/"session.json")["layout"]["layout_id"]==pair["layout"]
            n=len(list(d.glob("decision-*-request.json")))
            for i in range(n):
                row=read(d/f"decision-{i:06}.json")
                if not row["returned_accepted"]:continue
                p=row["payload"];o=obs_at(d,i);ticket=o["contact"]["pending"]
                label=int(any(a['op']=='continue_release' for a in p.get('requests',[])))
                phase={beg-1:"descent",beg:"begin",beg+1:"p100",beg+2:"p200",beg+3:"cleared"}.get(i,"other")
                assert label==int(phase in ("p100","p200"))
                item=dict(source=source,seed=pair["seed"],version=version,event=i,phase=phase,label=label,x=features(o).tolist())
                if label:
                    assert ticket==dict(kind="release",arms=["arm_0"],cursor=100 if phase=="p100" else 200,budget=300)
                    f=fixed_fields(net,d,i)
                    arm_ok=[f"arm_{j}" for j,on in enumerate(f["members"]) if on]==ticket["arms"]
                    item.update(frozen=f,arm_ok=arm_ok,budget_ok=f["ticks"]<=ticket["budget"]-ticket["cursor"],
                                same_ticks=f["ticks"]==p["duration_steps"],exact=f["payload"]==p)
                elif phase=="cleared":
                    assert ticket is None
                rows.append(item)
    assert Counter(r["phase"] for r in rows if r["label"])==dict(p100=56,p200=28)
    assert sum(r["phase"]=="cleared" for r in rows)==28
    return rows

def fit(rows):
    # Equal layout, then source, then phase weight; duplicated old/fresh windows share their phase's weight.
    seeds=set(r["seed"] for r in rows)
    sources={s:{r["source"] for r in rows if r["seed"]==s} for s in seeds}
    phases={r["source"]:{q["phase"] for q in rows if q["source"]==r["source"]} for r in rows[::1] if r["phase"]=="cleared"}
    counts=Counter((r["source"],r["phase"]) for r in rows)
    wt=np.asarray([1/(len(seeds)*len(sources[r["seed"]])*len(phases[r["source"]])*counts[r["source"],r["phase"]]) for r in rows])
    assert np.isclose(wt.sum(),1)
    x=np.array([r["x"]+[1.] for r in rows]);y=np.array([r["label"] for r in rows])
    def obj(w):
        z=x@w
        return wt@(np.logaddexp(0,z)-y*z)+.0005*(w[:-1]@w[:-1]),x.T@(wt*(expit(z)-y))+.001*np.r_[w[:-1],0.]
    res=minimize(obj,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options={"gtol":1e-10,"ftol":1e-14,"maxiter":500})
    assert res.success
    return res.x[:-1],res.x[-1]

def main():
    rows=collect()
    save("windows.json",rows)
    preds=[];folds={};orig=read(C/"results.json")
    for seed in sorted(set(r["seed"] for r in rows)):
        train=[r for r in rows if r["seed"]!=seed]
        test=[r for r in rows if r["seed"]==seed]
        assert not ({r["source"] for r in train}&{r["source"] for r in test})
        w,b=fit(train)
        for r in test:
            z=float(np.array(r["x"])@w+b)
            cont=bool(z>0)
            preds.append(dict(seed=seed,source=r["source"],version=r["version"],event=r["event"],phase=r["phase"],
                       selected=cont,margin=z,operable=cont and r.get("arm_ok",False) and r.get("budget_ok",False) and r["frozen"]["payload"] is not None,
                       schedule=cont and r.get("arm_ok",False) and r.get("same_ticks",False) and r["frozen"]["payload"] is not None,
                       exact=cont and r.get("exact",False)))
        folds[seed]=dict(weights=w.tolist(),bias=b)
    summaries={}
    for seed in [*folds,"total"]:
        rr=[r for r in preds if seed=="total" or r["seed"]==seed]
        def stats(phase,version):
            sel=[r for r in rr if r["phase"]==phase and r["version"]==version]
            return dict(n=len(sel),**{k:sum(r[k] for r in sel) for k in ["selected","operable","schedule","exact"]})
        ids={r["source"] for r in rr}
        paired=sum(all(r["schedule"] for r in rr if r["source"]==i and r["version"]=="old" and r["phase"] in ("p100","p200")) for i in ids)
        summaries[seed]=dict(old100=stats("p100","old"),fresh100=stats("p100","fresh"),old200=stats("p200","old"),
                  cleared=stats("cleared","old"),sources=len(ids),paired_schedule=paired,
                  other_false=sum(r["selected"] for r in rr if r["phase"] not in ("p100","p200")))
    # Reuse archived held-fold non-continuation decisions only when C did not select class 7,
    # and verify the head's margin leaves each at its original competing action.
    pairs=orig["per_pair"]["fusion"]
    stable=all(all(a[0]!=7 for a in p["decisions"]) for p in pairs) and not any(r["selected"] for r in preds if r["version"]=="fresh" and r["phase"] in ("descent","begin"))
    s=summaries["total"]
    gate=dict(majority_paired=s["paired_schedule"]*2>s["sources"],no_false_after_clear=s["cleared"]["selected"]==0,
              original_metrics_preserved=stable)
    w,b=fit(rows)
    save("readout.json",dict(features=NAMES,weights=w.tolist(),bias=float(b)))
    save("evaluation.json",dict(folds=folds,summaries=summaries,gate=gate,passed=all(gate.values()),
             original_counts=orig["totals"]["fusion"],predictions=preds))
    print(s,gate,flush=True)
if __name__=="__main__":main()
