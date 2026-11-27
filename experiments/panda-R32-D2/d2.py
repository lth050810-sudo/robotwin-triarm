"""D2: categorical predicted conditions and an absolute three-bit support readout."""
from pathlib import Path
import sys
from collections import Counter
import torch
from torch.nn import functional as F

J=Path(__file__).resolve().parent
R=J.parent/"panda-members-R32"
sys.path.insert(0,str(R))
from ablate import Correction

def categories(actions, pending):
    kind=actions.argmax(1)
    return kind,torch.cat([F.one_hot(kind,8).float(),pending],dim=1)

def members_for_kind(scores,kind):
    valid=scores.clone()
    valid[kind>=2,0]=-torch.inf
    return valid.argmax(1)

def support_condition(fixed, member):
    return torch.cat([fixed,F.one_hot(member,8).float()],dim=1)

def infer(models,xyz,action,pending,base_member):
    mean,std,member_net,support_net=models
    geo=(xyz-mean)/std
    kind,fixed=categories(action,pending)
    cond=torch.cat([fixed,torch.zeros_like(base_member)],dim=1)
    member_scores=base_member+member_net(geo,cond)
    mask=members_for_kind(member_scores,kind)
    support_scores=support_net(torch.zeros_like(geo),support_condition(fixed,mask))
    return kind,mask,member_scores,support_scores

def fit(x,action,pending,base_member,rows,tr):
    mean=x[tr].mean((0,2,3),keepdim=True)
    std=x[tr].std((0,2,3),keepdim=True).clamp_min(.001)
    geo=(x[tr]-mean)/std
    kind,fixed=categories(action[tr],pending[tr])
    m=base_member[tr]
    strata=[(rows[i]["seed"],rows[i]["arm"],rows[i]["phase"]) for i in tr]
    freq=Counter(strata)
    w=torch.tensor([1/freq[key] for key in strata],dtype=torch.float32)
    def train(width,inputs,conditions,base,target):
        torch.manual_seed(42)
        head=Correction(width)
        opt=torch.optim.AdamW(head.parameters(),lr=.003)
        for _ in range(260):
            output=head(inputs,conditions)
            scores=base+output if base is not None else output
            losses=(F.cross_entropy(scores,target,reduction="none") if width==8 else
                    F.binary_cross_entropy_with_logits(scores,target,reduction="none").mean(1))
            objective=((losses+.0002*output.square().mean(1))*w).sum()/w.sum()
            opt.zero_grad()
            objective.backward()
            opt.step()
        return head.eval()
    cond=torch.cat([fixed,torch.zeros_like(m)],dim=1)
    member_net=train(8,geo,cond,m,torch.tensor([rows[i]["member"] for i in tr]))
    with torch.no_grad():
        predicted=members_for_kind(m+member_net(geo,cond),kind)
    y=torch.tensor([[(rows[i]["support"]>>j)&1 for j in range(3)] for i in tr],dtype=torch.float32)
    support_net=train(3,torch.zeros_like(geo),support_condition(fixed,predicted),None,y)
    return mean,std,member_net,support_net

def save_model(path,models):
    mean,std,m,s=models
    torch.save(dict(mean=mean,std=std,member=m.state_dict(),support=s.state_dict()),path)

def load_model(path):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    m,s=Correction(8).eval(),Correction(3).eval()
    m.load_state_dict(ck["member"])
    s.load_state_dict(ck["support"])
    return ck["mean"],ck["std"],m,s
