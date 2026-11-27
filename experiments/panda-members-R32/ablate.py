"""Paired leave-one-layout-out comparisons of member and support readouts."""
import hashlib
import sys
from collections import Counter,defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from inventory import B,J,read,save
sys.path.insert(0,str(B/"panda-history-20261120-R2/candidate/src"))
from policy.robofactory_dp_panda.codec import KINDS,_validate

def bits(mask):
    return [i for i in range(3) if mask & (1<<i)]

class Correction(nn.Module):
    def __init__(self,nout):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(15,12,3,padding=1),nn.SiLU(),nn.AvgPool2d(4),nn.Flatten(),
                                   nn.Linear(192,32),nn.LayerNorm(32),nn.SiLU())
        self.hidden=nn.Sequential(nn.Linear(32+8+9+8,48),nn.SiLU(),nn.Linear(48,nout))
        nn.init.zeros_(self.hidden[-1].weight)
        nn.init.zeros_(self.hidden[-1].bias)
    def forward(self,xyz,cond):
        return self.hidden(torch.cat([self.encoder(xyz),cond],dim=1))

def syntax(k,m,s,ticks):
    arms=bits(m)
    items=[]
    for i in arms:
        a=dict(arm=f"arm_{i}",object=f"block_{i}")
        if k>=2:
            a["op"]=KINDS[k]
        if s & (1<<i):
            a["support"]="table" if i==0 else f"block_{i-1}"
        items.append(a)
    if k<2:
        # A syntactically valid placeholder isolates discrete packet fields.
        packet=dict(kind="move",action_type=("qpos","ee")[k],action=[0,0,0,1,0,0,0,0]*3,holding=items)
    else:
        packet=dict(kind="contact",requests=items,duration_steps=ticks)
    errors=[]
    if k in (6,7) and len(arms)>1:
        errors.append("multi_release")
    if k==6 and m & ~s:
        errors.append("missing_support")
    try:
        _validate(packet)
        assert not errors
    except ValueError as exc:
        if not errors:
            errors.append("other_syntax")
        return errors,str(exc)
    return [],None

def assess(rows):
    c=Counter({key:0 for key in ("multi_release","missing_support","other_syntax","syntax_invalid",
                                  "move_omission","move_with_wrong_kind","extra_move_arms","dual_hold_move_n",
                                  "dual_hold_move_member_ok","triple_hold_move_n","triple_hold_move_member_ok")})
    blue=defaultdict(dict)
    for r in rows:
        k,m,s=r["pred"]
        c["windows"]+=1
        exact=k==r["kind"] and m==r["member"] and s==r["support"] and (k<2 or r["ticks"]==r["estimated_ticks"])
        errors,reason=syntax(k,m,s,r["estimated_ticks"])
        r["violations"]=errors
        r["parser_error"]=reason
        r["exact_discrete_request"]=exact
        c["syntax_invalid"]+=int(bool(reason))
        for err in errors:
            c[err]+=1
        c["member_exact"]+=int(m==r["member"])
        c["support_exact"]+=int(s==r["support"])
        if r["kind"]<2:
            c["teacher_moves"]+=1
            c["move_omission"]+=int(k<2 and r["member"] & ~m != 0)
            c["extra_move_arms"]+=int(k<2 and m & ~r["member"] != 0)
            c["move_with_wrong_kind"]+=int(k>=2)
            if r["member"].bit_count() in (2,3):
                key="dual_hold_move" if r["member"].bit_count()==2 else "triple_hold_move"
                c[key+"_n"]+=1
                c[key+"_member_ok"]+=int(k<2 and m==r["member"])
        if r["kind"] in (6,7):
            key=("blue","red","green")[r["arm"]]
            c[key+"_release_n"]+=1
            c[key+"_release_exact"]+=int(exact)
            c[key+"_"+r["phase"]+"_exact"]+=int(exact)
        if r["source"].startswith("blue"):
            blue[r["source"]][r["phase"]]=(k,m,s,exact)
    for phases in blue.values():
        assert set(phases)=={"begin","p100","p200","cleared","move"}
        c["blue_pairs"]+=1
        for phase in ["p100","p200","begin"]:
            c[phase+"_exact"]+=int(phases[phase][3])
        c["two_continues"]+=int(all(phases[p][3] for p in ("p100","p200")))
        c["false_continue_cleared"]+=int(phases["cleared"][0]==7)
        c["early"]+=int(phases["move"][0]==6)
        c["complete_move"]+=int(phases["move"][3])
        c["pair_correct"]+=int(phases["move"][3] and phases["begin"][3])
    return c

def run():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    cases=read(J/"inventory.json")
    rows=[]
    blocks=[]
    for case in cases:
        src=J/"cache"/case["name"]
        v=read(src.with_suffix(".json"))
        assert len(v["records"])==len(case["goals"])
        rows.extend(v["records"])
        with np.load(src.with_suffix(".npz")) as f:
            blocks.append(f["xyz"])
    seeds=np.array([r["seed"] for r in rows])
    layouts=sorted(set(seeds))
    assert len(layouts)==7 and len(rows)==287
    x=torch.from_numpy(np.concatenate(blocks)).flatten(1,2)
    def mat(key):
        return torch.tensor([r[key] for r in rows],dtype=torch.float32)
    act,pend,ms,ss=map(mat,["action","pending","m","s"])
    ym=mat("member").long()
    ys=torch.tensor([[(r["support"]>>a)&1 for a in range(3)] for r in rows],dtype=torch.float32)
    preds={g:[] for g in "ABCD"}
    folds={}
    weights_dir=J/"folds"
    weights_dir.mkdir(exist_ok=True)
    for seed in layouts:
        tr=np.flatnonzero(seeds!=seed)
        te=np.flatnonzero(seeds==seed)
        mean=x[tr].mean((0,2,3),keepdim=True)
        std=x[tr].std((0,2,3),keepdim=True).clamp_min(.001)
        geo=(x-mean)/std
        fixed=torch.cat([act/10,pend],1)
        def train(name,base,cond,target):
            torch.manual_seed(42)
            model=Correction(base.shape[1])
            inputs=torch.zeros_like(geo) if name=="D" else geo
            assert torch.equal(base[te]+model(inputs[te],cond[te]),base[te])
            opt=torch.optim.AdamW(model.parameters(),lr=.003)
            strata=[(int(seeds[i]),rows[i]["arm"],rows[i]["phase"]) for i in tr]
            freq=Counter(strata)
            w=torch.tensor([1/freq[key] for key in strata],dtype=torch.float32)
            for _ in range(260):
                delta=model(inputs[tr],cond[tr])
                scores=base[tr]+delta
                loss=(F.cross_entropy(scores,target[tr],reduction="none") if base.shape[1]==8 else
                      F.binary_cross_entropy_with_logits(scores,target[tr],reduction="none").mean(1))
                obj=((loss+.0002*delta.square().mean(1))*w).sum()/w.sum()
                opt.zero_grad()
                obj.backward()
                opt.step()
            torch.save(dict(model=model.state_dict(),mean=mean,std=std),weights_dir/f"{seed}-{name}.pt")
            with torch.no_grad():
                return base+model(inputs,cond)
        blank=torch.zeros(len(rows),25)
        conditional=blank.clone()
        conditional[:,:17]=fixed
        bm=train("B",ms,blank,ym)
        cm=train("C",ms,conditional,ym)
        dep=conditional.clone()
        dep[:,17:]=cm.detach()/10
        ds=train("D",ss,dep,ys)
        folds[int(seed)]={}
        for name,m,s in [("A",ms,ss),("B",bm,ss),("C",cm,ss),("D",cm,ds)]:
            test=[]
            for i in te:
                k=int(act[i].argmax())
                choice=m[i].clone()
                if k>=2:
                    choice[0]=-torch.inf
                member=int(choice.argmax())
                support=sum(1<<j for j in bits(member) if s[i,j]>0)
                test.append(dict(rows[i],pred=[k,member,support],member_scores=m[i].tolist(),support_scores=s[i].tolist()))
            folds[int(seed)][name]=assess(test)
            preds[name].extend(test)
    total={g:assess(v) for g,v in preds.items()}
    a=total["A"]
    def compare(d):
        return dict(complete=len(rows)==287 and d["blue_pairs"]==28,
              both=d["two_continues"]>=max(26,a["two_continues"]),second=d["p200_exact"]==28,
              clear=d["false_continue_cleared"]==0,blue_begin=d["begin_exact"]>=a["begin_exact"],
              blue_full_move=d["complete_move"]>=a["complete_move"],blue_pair=d["pair_correct"]>=a["pair_correct"],
              red=d["red_release_exact"]>=a["red_release_exact"],green=d["green_release_exact"]>=a["green_release_exact"],
              red_green_by_phase=all(d[c+"_"+p+"_exact"]>=a[c+"_"+p+"_exact"] for c in ("red","green") for p in ("begin","p100","p200")),
              fewer_missing=d["move_omission"]<a["move_omission"],fewer_multi=d["multi_release"]<a["multi_release"],
              grammar=d["syntax_invalid"]<=a["syntax_invalid"])
    gates={g:compare(total[g]) for g in "BCD"}
    gate=gates["D"]
    save(J/"heldout.json",preds)
    save(J/"scores.json",dict(folds=folds,total=total,gates=gates,gate=gate,passed=all(gate.values()),
                              row_sha256=hashlib.sha256(repr([(r["source"],r["event"]) for r in rows]).encode()).hexdigest()))
if __name__=="__main__":
    run()
