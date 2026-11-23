"""Leave one training layout out of the incremental fit. Fixed recipe, no test-set inputs."""
import sys
import json
from pathlib import Path

import torch
from torch.nn import functional as F

J = Path(__file__).resolve().parent
B = J.parent
R = B / "panda-takeover-R26"
sys.path.insert(0, str(B / "panda-release-diagnosis-R18"))
import diagnose as prior
from evidence import blue, releases
from policy.robofactory_dp_panda.train import save_checkpoint

heads = prior.heads
read = prior.read
manifests = [B / name / "dataset.json" for name in (
    "panda-blue-correction-R10", "panda-onpolicy-R13", "panda-arrival-R15",
    "panda-teacher-release-R19", "panda-direction-R21", "panda-takeover-R26")]
manifests.append(R / "auxiliary.json")


def save(name, value):
    (J / name).write_text(json.dumps(value, indent=2) + "\n")


def ready(g):
    return g["xy_mm"] < 25 and -1 <= g["gap_mm"] <= .3


@torch.no_grad()
def pairs(net):
    xs, base, meta, exclusions = [], [], [], {}
    keys = set()
    protocol = read(B / "panda-onpolicy-R13/protocol.json")
    for manifest in manifests:
        for episode in read(manifest)["episodes"]:
            if episode["split"] != "train":
                continue
            name = manifest.parent.name + "/" + episode["id"]
            d = Path(episode["records"][0]["observation_file"]).parents[1]
            layout = read(d / "decisions/session.json")["layout"]["layout_id"]
            assert layout in protocol["old_layout_ids"] and layout not in protocol["held_out"]
            rows = heads.rows(d)
            release = releases(rows)[0]
            move = release - 1
            a, b = rows[move:release+1]
            op, mem = heads.fields(a["payload"])
            requests = b["payload"]["requests"]
            if not (op in (0,1) and all(mem) and a["returned_accepted"] and a["feedback"]["executed_steps"] > 0
                    and a["end_step"] == b["observation_step"] and len(requests)==1 and requests[0]["support"]=="table"):
                exclusions[name] = "previous action or release payload"
                continue
            steps = [r["observation_step"] for r in (a,b)]
            end = min(rows[-1]["end_step"], b["observation_step"]+2500)
            g = blue(d,steps[0],end,teacher=True,decision_steps=steps)
            start, arrival = [g["boundaries"][s] for s in steps]
            if ready(start) or not ready(arrival) or start["gap_mm"] <= arrival["gap_mm"] or g["stable_steps"] < 100:
                exclusions[name] = dict(start=start, arrival=arrival, stable=g["stable_steps"])
                continue
            ctx, logits, hashes = [], [], []
            for i in (move,release):
                z,h,m = heads.encode(d,rows,i)
                assert all(state=="HELD" for state in m["window"][-1]["states"].values())
                c=net.context(z.reshape(1,-1))[0]
                s=prior.logits(net,z,h)
                ctx.append(c)
                logits.append(s["selected"] + s["member_logits"])
                hashes.extend(prior.sha(d/"decisions"/(heads.tag(t)+suffix))
                              for t in range(i-2,i+1) for suffix in (".npz","-request.json"))
            # Identical context pairs get only one vote even across repeated branches.
            fingerprint = torch.stack(ctx).cpu().numpy().tobytes()
            if fingerprint in keys:
                exclusions[name]="duplicate encoded pair"
                continue
            keys.add(fingerprint)
            xs.append(torch.stack(ctx))
            base.append(logits)
            meta.append(dict(name=name,folder=str(d.relative_to(B)),layout=layout,events=[move,release],
                             start=start,arrival=arrival,stable=g["stable_steps"],move_kind=op,
                             duration=b["payload"]["duration_steps"],hashes=hashes))
    save("pairs.json",dict(admitted=meta,excluded=exclusions))
    return torch.stack(xs), torch.tensor(base,device="cuda"), meta


def fit(x,b,idx,layouts):
    # Two additive logit corrections: begin_release and the three-arm member class.
    layer=torch.nn.Linear(256,2,device="cuda")
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    optim=torch.optim.AdamW(layer.parameters(),lr=0.0001)
    groups=[torch.tensor([i for i in idx if layouts[i]==k],device="cuda") for k in sorted({layouts[i] for i in idx})]
    for step in range(200):
        delta=layer(x)
        k=b[:,:,6]-b[:,:,:2].amax(-1)+delta[:,:,0]
        m=b[:,:,15]-b[:,:,9]+delta[:,:,1]
        loss=(F.softplus(k[:,0])+F.softplus(-k[:,1])+F.softplus(-m[:,0])+F.softplus(m[:,1])+
              .5*F.softplus(2+k[:,0]-k[:,1])+.5*F.softplus(2+m[:,1]-m[:,0])+.04*delta.square().mean((1,2)))
        optim.zero_grad()
        torch.stack([loss[group].mean() for group in groups]).mean().backward()
        optim.step()
    return layer


def score(b, meta):
    entries=[]
    for a,v in zip(b,meta):
        k=a[:,:8].argmax(1).tolist()
        members=[int(row[8+(kind>=2):].argmax())+int(kind>=2) for row,kind in zip(a,k)]
        move=k[0]==v["move_kind"] and members[0]==7
        release=k[1]==6 and members[1]==1
        entries.append(dict(kind=k,members=members,move=move,release=release,pair=move and release))
    return entries


def main():
    assert prior.sha(R/"trained.pt")==read(R/"training.json")["weights"]
    torch.manual_seed(42)
    net=prior.load_checkpoint(R/"trained.pt","cuda")[0].eval().requires_grad_(False)
    x,b,meta=pairs(net)
    layouts=[v["layout"] for v in meta]
    cv=b.clone()
    fitting={}
    for group in sorted(set(layouts)):
        train=[i for i,g in enumerate(layouts) if g!=group]
        test=[i for i,g in enumerate(layouts) if g==group]
        layer=fit(x,b,train,layouts)
        delta=layer(x[test]).detach()
        fitted=b[train].clone()
        adjustments=layer(x[train]).detach()
        fitted[:,:,6]+=adjustments[:,:,0]
        fitted[:,:,15]+=adjustments[:,:,1]
        training_meta=[meta[i] for i in train]
        fitting[group]=dict(indices=train,before=score(b[train],training_meta),after=score(fitted,training_meta))
        cv[test,:,6]+=delta[:,:,0]
        cv[test,:,15]+=delta[:,:,1]
    old,new=score(b,meta),score(cv,meta)
    counts=lambda rows:{k:sum(s[k] for s in rows) for k in ("move","release","pair")}
    o,n=counts(old),counts(new)
    # Require a net pair improvement without reducing either component.
    passed=n["pair"]>o["pair"] and n["move"]>=o["move"] and n["release"]>=o["release"]
    save("validation.json",dict(before=o,after=n,pass_gate=passed,baseline=old,out_of_fold=new,layouts=layouts))
    save("fit-check.json",fitting)
    print(o,n,passed,flush=True)
    if passed:
        layer=fit(x,b,list(range(len(x))),layouts)
        offset=2*(317+net.member_width)
        with torch.no_grad():
            for j,row in enumerate((6,15)):
                net.discrete.weight[offset+row].add_(layer.weight[j])
                net.discrete.bias[offset+row].add_(layer.bias[j])
        save_checkpoint(J/"trained.pt",net,dict(parent=prior.sha(R/"trained.pt"),seed=42))
        save("training.json",dict(weights=prior.sha(J/"trained.pt")))


if __name__=="__main__":
    main()
