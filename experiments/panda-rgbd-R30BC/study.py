"""Fixed-recipe seven-layout comparison. Physical measurements are read only after prediction for stratification."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

J=Path(__file__).resolve().parent
COL=[0,1,6]
GROUPS=("R26","XYZ","fusion","shuffle")
METRICS=("early","move","release","pair")
DEVICE="cuda"

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial=nn.Sequential(nn.Conv2d(5,12,3,padding=1),nn.SiLU(),nn.AvgPool2d(2),
                                   nn.Conv2d(12,12,3,padding=1),nn.SiLU(),nn.AvgPool2d(2))
        self.project=nn.Sequential(nn.Linear(3*12*4*4,64),nn.LayerNorm(64),nn.SiLU())
    def forward(self,x):
        return self.project(self.spatial(x.flatten(0,1)).reshape(len(x),-1))

class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=Encoder()
        self.out=nn.Linear(64,3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
    def forward(self,x,base):
        d=self.out(self.encoder(x))
        pred=base.clone()
        pred[:,COL]+=d
        return pred,d

class Pure(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=Encoder()
        self.project=nn.Linear(64,256)
        with np.load(J/"frozen-head.npz") as a:
            for key in a.files:
                self.register_buffer(key,torch.tensor(a[key],dtype=torch.float32))
    def forward(self,xyz):
        ctx=self.project(self.encoder(xyz))
        scores=F.linear(ctx,self.w,self.b)
        scores[:,4]=scores[:,4]+ctx@self.hold_w+self.hold_b
        return scores

def predictions(scores):
    kinds=scores[:,:8].argmax(1)
    mem=scores[:,8:].clone()
    mem[kinds>=2,0]=-torch.inf
    return torch.stack([kinds,mem.argmax(1)],1).cpu().numpy()

def grouped(loss,layouts):
    return torch.stack([loss[np.flatnonzero(layouts==layout)].mean() for layout in sorted(set(layouts))]).mean()

def fit(name,x,base,idx,y,m,layouts):
    torch.manual_seed(42)
    pure=name=="XYZ"
    model=(Pure() if pure else Residual()).to(DEVICE)
    optim=torch.optim.AdamW(model.parameters(),lr=.001)
    train=idx.copy()
    if name=="shuffle":
        # Shuffle whole three-frame windows within each training layout. Test data remain paired.
        rng=np.random.default_rng(42)
        for g in sorted(set(layouts[idx])):
            loc=np.flatnonzero(layouts[idx]==g)
            order=rng.permutation(loc)
            train[order]=idx[np.roll(order,1)]
        assert not np.any(train==idx)
    if not pure:
        init,delta=model(x,base)
        assert torch.equal(init,base) and int(delta.count_nonzero())==0
    for _ in range(200):
        if pure:
            s=model(x[train])
            loss=F.cross_entropy(s[:,:8],y[idx],reduction="none")+F.cross_entropy(s[:,8:],m[idx],reduction="none")
        else:
            s,d=model(x[train],base[idx])
            loss=F.cross_entropy(s[:,:8],y[idx],reduction="none")+.04*d.square().mean(1)
        optim.zero_grad()
        grouped(loss,layouts[idx]).backward()
        optim.step()
    return model.eval(),train.tolist()

def linear(features,base,truth,tr,te):
    # Same least-squares residual target as R29; held layout never enters the solve.
    a=np.column_stack([features,np.ones(len(features),dtype=np.float32)])
    b=base[:,COL].copy()
    for i in tr:
        b[i,COL.index(int(truth[i]))]=base[i,:8].max()+2
    w,_,rank,_=np.linalg.lstsq(a[tr].astype(float),(b-base[:,COL])[tr],rcond=None)
    s=base[:,:8].copy()
    s[:,COL]+=a@w.astype(np.float32)
    pred=s.argmax(1)
    return dict(rank=int(rank),train=[int((pred[tr]==truth[tr]).sum()),len(tr)],
                test=[int((pred[te]==truth[te]).sum()),len(te)],
                pairs=int((pred[te]==truth[te]).reshape(-1,2).all(1).sum()),pred=pred[te].tolist())

def counts(rows):
    return {k:int(sum(r[k] for r in rows)) for k in METRICS}

def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    meta=json.loads((J/"dataset.json").read_text())
    layouts=np.repeat([p["layout"] for p in meta],2)
    planned=json.loads((J.parent/"panda-adjacent-R28/pairs.json").read_text())["admitted"]
    splits=sorted({p["layout"] for p in planned})
    assert len(splits)==7 and set(layouts)<=set(splits)
    y=np.array([[p["move_kind"],6] for p in meta]).ravel()
    m=np.tile([7,1],len(meta))
    x=torch.tensor(np.load(J/"xyz-grid.npy"),device=DEVICE)
    with np.load(J/"r26.npz") as a:
        base=torch.tensor(a["scores"],device=DEVICE)
        ctx=a["ctx"]
        assert np.array_equal(predictions(base)[:,1],a["decoded"])
    labels,members=[torch.tensor(a,device=DEVICE) for a in (y,m)]
    folds={}
    allrows={k:[] for k in GROUPS}
    for layout in splits:
        tr=np.flatnonzero(layouts!=layout)
        te=np.flatnonzero(layouts==layout)
        if not len(te):
            folds[layout]=dict(seed=None,N=0,metrics={k:counts([]) for k in GROUPS},
                               near={k:counts([]) for k in GROUPS},separability={},shuffle_map=None)
            continue
        fold=dict(seed=meta[te[0]//2]["seed"],metrics={},separability={},shuffle_map=None)
        fold.update(N=len(te)//2,near={})
        for name in GROUPS:
            if name=="R26":
                s=base[te]
            else:
                model,mapping=fit(name,x,base,tr,labels,members,layouts)
                with torch.no_grad():
                    if name=="XYZ":
                        s=model(x[te])
                    else:
                        s,_=model(x[te],base[te])
                        assert torch.equal(s[:,8:],base[te,8:])
                        if name=="shuffle":
                            fold["shuffle_map"]=list(zip(tr.tolist(),mapping))
                        else:
                            features=model.encoder(x).cpu().numpy()
                            for f,v in [("R26",ctx),("fusion",np.column_stack([ctx,features]))]:
                                fold["separability"][f]=linear(v,base.cpu().numpy(),y,tr,te)
            pred=predictions(s).reshape(-1,2,2)
            rows=[]
            for t,(a,b) in zip(te[::2],pred):
                p=meta[t//2]
                mv=bool(a[0]==p["move_kind"] and a[1]==7)
                rel=bool(b[0]==6 and b[1]==1)
                rows.append(dict(idx=p["idx"],layout=layout,seed=p["seed"],near=p["start"]["gap_mm"]<=1,
                                 early=bool(a[0]==6),move=mv,release=rel,pair=mv and rel,
                                 decisions=[a.tolist(),b.tolist()]))
            allrows[name].extend(rows)
            fold["metrics"][name]=counts(rows)
            fold["near"][name]=counts([r for r in rows if r["near"]])
        folds[layout]=fold
    totals={k:counts(v) for k,v in allrows.items()}
    near={k:counts([r for r in v if r["near"]]) for k,v in allrows.items()}
    b,f=totals["R26"],totals["fusion"]
    gate=dict(pair=f["pair"]>b["pair"],early=f["early"]<b["early"],move=f["move"]>=b["move"],release=f["release"]>=b["release"])
    out=dict(N=len(meta),near_N=sum(p["start"]["gap_mm"]<=1 for p in meta),folds=folds,totals=totals,near=near,
             gate=gate,eligible=all(gate.values()),per_pair=allrows)
    (J/"results.json").write_text(json.dumps(out,indent=2)+"\n")
    print(totals,near,gate)

if __name__=="__main__":
    main()
