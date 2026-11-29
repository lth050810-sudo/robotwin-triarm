"""R33A. Two independent learned categorical/member and per-arm/support readouts."""
import hashlib,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

J=Path(__file__).resolve().parent
B=J.parent
R=B/"panda-members-R32"
sys.path.insert(0,str(R))
from ablate import assess
from inventory import read,save
sys.path.insert(0,str(B/"panda-R32-D2"))
from evaluate import gates

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def feature(kind,contact,fb):
    # Numeric reason payloads and absolute clock fields never enter either head.
    arms=tuple(f"arm_{i}" for i in range(3))
    states=[contact["states"][a] for a in arms]
    assert set(states)<={"HELD","FREE"}
    ticket=contact["pending"] or {}
    budget=ticket.get("budget",0)
    reason=fb.get("reason")
    code=reason.get("code") if isinstance(reason,dict) else ("request_rejected" if reason else None)
    return np.float32([*(kind==j for j in range(8)),*(v=="HELD" for v in states),
                       *(ticket.get("kind")==s for s in (None,"close","hold","release")),
                       *(a in ticket.get("arms",[]) for a in arms),ticket.get("cursor",0)/max(1,budget),budget/100,
                       fb.get("accepted") is not None,fb.get("accepted") is True,fb.get("safety_abort") is True,
                       np.log1p(fb.get("executed_steps") or 0)/6,code is None,code=="release_approach_required",
                       code not in (None,"release_approach_required")])

def dataset():
    rows,vec=[],[]
    checked=read(R/"verification.json")
    for c in read(R/"inventory.json"):
        p=R/"cache"/(c["name"]+".json")
        assert sha(p)==checked["paired_files"][c["name"]][".json"]
        meta=read(p)
        d=R/meta["folder"]/"decisions"
        for r in meta["records"]:
            i=r["event"]
            o=read(d/f"decision-{i:06}-request.json")["observation"]
            assert o["sim_step"]==o["previous_result"]["sim_step"]
            k=int(np.argmax(r["action"]))
            vec.append(feature(k,o["contact"],o["previous_result"]))
            # Only target fields, frozen decision, and metadata for splitting/scoring.
            rows.append({key:r[key] for key in ("source","event","seed","arm","phase","kind","member","support","ticks","estimated_ticks")}|{"frozen_kind":k})
    keys=[(r["source"],r["event"]) for r in rows]
    assert len(set(keys))==len(rows)==287 and hashlib.sha256(repr(keys).encode()).hexdigest()==read(R/"scores.json")["row_sha256"]
    return rows,torch.from_numpy(np.stack(vec))

def target_inputs():
    targets={}
    for seed,i in ((2026112201,37),(2026112202,37),(2026112202,64)):
        path=B/"panda-continue-R31"/f"R31-{seed}"; d=path/"retest"; tag=d/"decisions"/f"decision-{i:06}-request.json"
        h=json.loads((path/"heads.jsonl").read_text().splitlines()[i])
        pred=read(d/f"prediction-{i:06}.json")
        if tag.exists():
            o=read(tag)["observation"];c=o["contact"];fb=o["previous_result"];step=o["sim_step"]
        else:
            last=read(d/"decisions"/f"decision-{i-1:06}.json");fb=last["feedback"];c=fb["policy_contact"];step=last["end_step"]
        assert step==fb["sim_step"]==pred["observation_step"]
        k=int(np.argmax(h["selection_logits"]));assert k==pred["prediction"]["kind"]
        targets[f"{seed}:{i}"]=dict(x=feature(k,c,fb).tolist(),kind=k,states=c["states"],pending=c["pending"],
                                    prev_steps=fb["executed_steps"],step=step,source="request" if tag.exists() else "previous receipt")
    return targets

def head(n,k):
    return nn.Sequential(nn.Linear(n,48),nn.SiLU(),nn.Linear(48,k))

def decode(logits,k):
    scores=logits.clone()
    scores[k>=2,0]=-torch.inf  # existing R31 protocol decoder
    return scores.argmax(1)

def learn(x,rows,ids):
    u=x[ids]
    strata=[(rows[i]["seed"],rows[i]["arm"],rows[i]["phase"]) for i in ids]
    counts=Counter(strata);w=torch.tensor([1/counts[s] for s in strata])
    def train(a,y,k):
        torch.manual_seed(42);net=head(a.shape[1],k);opt=torch.optim.AdamW(net.parameters(),lr=.003)
        for _ in range(260):
            logits=net(a)
            loss=F.cross_entropy(logits,y,reduction="none") if k==8 else F.binary_cross_entropy_with_logits(logits,y,reduction="none").mean(1)
            opt.zero_grad();(((loss+.0002*logits.square().mean(1))*w).sum()/w.sum()).backward();opt.step()
        return net.eval()
    m=train(u,torch.tensor([rows[i]["member"] for i in ids]),8)
    with torch.no_grad():mm=decode(m(u),u[:,:8].argmax(1))
    s=train(torch.cat((u,F.one_hot(mm,8).float()),1),torch.tensor([[(rows[i]["support"]>>a)&1 for a in range(3)] for i in ids]).float(),3)
    return m,s

@torch.inference_mode()
def infer(m,s,x):
    k=x[:,:8].argmax(1);ms=m(x);members=decode(ms,k)
    ss=s(torch.cat((x,F.one_hot(members,8).float()),1))
    masks=(ss>0).long()@torch.tensor([1,2,4])
    return [dict(pred=[int(kk),int(mm),int(sp)],member_scores=v.tolist(),support_scores=w.tolist()) for kk,mm,sp,v,w in zip(k,members,masks&members,ms,ss)]

def ambiguity(rows,x,ids):
    groups=defaultdict(list)
    for i in ids:groups[tuple(x[i].tolist())].append(i)
    mixed=[];best=0
    for group in groups.values():
        counts=Counter(rows[i]["support"] for i in group)
        best+=max(counts.values())
        if len(counts)>1:
            mixed.append(dict(counts=counts,examples=[[rows[i]["source"],rows[i]["event"],rows[i]["support"]] for i in group]))
    return dict(n=len(ids),distinct=len(groups),empirical_ceiling=best,mixed=mixed)

def main():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    rows,x=dataset();targets=target_inputs();q=torch.tensor([r["x"] for r in targets.values()])
    seeds=np.array([r["seed"] for r in rows]);oof=[]; folds={};folder=J/"weights";folder.mkdir()
    for seed in [*sorted(set(seeds)),"all"]:
        train=np.arange(len(rows)) if seed=="all" else np.flatnonzero(seeds!=seed)
        net,sup=learn(x,rows,train)
        torch.save({"m":net.state_dict(),"s":sup.state_dict()},folder/f"{seed}.pt")
        for t,score in zip(targets.values(),infer(net,sup,q)):
            t.setdefault("checks",{})[str(seed)]=score
        if seed=="all":continue
        te=np.flatnonzero(seeds==seed)
        part=[rows[i]|score for i,score in zip(te,infer(net,sup,x[te]))];oof.extend(part);folds[str(seed)]=assess(part)
    total=assess(oof); a=read(R/"scores.json")["total"]["A"];gate=gates(a,total)
    target_predictions=[t["checks"]["all"]["pred"] for t in targets.values()]
    gate["archived_moves_and_red_release"]=target_predictions==[[1,7,1],[0,7,1],[6,2,2]]
    summary=dict(total=total,reference=a,folds=folds,targets=targets,gate=gate,passed=all(gate.values()),
                 ambiguity={name:ambiguity(rows,x,idx) for name,idx in (("all",range(len(rows))),("teacher_moves",[i for i,r in enumerate(rows) if r["kind"]<2]))},
                 phases={phase:dict(n=sum(r["phase"]==phase for r in oof),support_ok=sum(r["phase"]==phase and r["support"]==r["pred"][2] for r in oof)) for phase in ("move","cleared","begin","p100","p200")})
    save(J/"results.json",summary);save(J/"oof.json",oof)
if __name__=="__main__":main()
