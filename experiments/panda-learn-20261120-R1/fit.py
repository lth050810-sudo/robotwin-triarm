"""One pre-specified intervention: supervised refit of only the current hold logit, from fixed public contexts."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
from torch.nn import functional as F
J=Path(__file__).resolve().parent;sys.path[:0]=[str(J/'candidate/src'),str(J/'candidate/upstream')]
from policy.robofactory_dp_panda.train import load_checkpoint,save_checkpoint
torch.set_num_threads(2)
a=np.load(J/'teacher-cache.npz');ix=a['pos'];ep=a['ep'][ix];ph=a['phase'][ix];y=a['kind'][ix];z=a['logits'][ix].astype(float);ctx=a['ctx'][ix].astype(float);ids=np.unique(ep);assert len(ids)==20
def fit(train):
    mean=ctx[train].mean(0);std=ctx[train].std(0).clip(.1)
    X=torch.from_numpy((ctx[train]-mean)/std); other=np.delete(z,4,axis=1).max(1)
    # Sign of margin determines hold vs its strongest rival; other classes never re-labelled.
    base=torch.tensor((z[:,4]-other)[train]);sign=torch.tensor(np.where(y[train]==4,1.,-1.))
    # Equal loss mass to each supervised phase and then each episode represented in that phase.
    weights=np.zeros(len(ep))
    for phase in ('secure','pre','post','other'):
        group=train&(ph==phase); ex=np.unique(ep[group])
        for e in ex:
            mask=group&(ep==e);weights[mask]=.25/len(ex)/mask.sum()
    W=torch.from_numpy(weights[train]);assert abs(W.sum()-1)<1e-8
    v=torch.zeros(256,dtype=torch.double,requires_grad=True);b=torch.zeros(1,dtype=torch.double,requires_grad=True)
    opt=torch.optim.LBFGS([v,b],max_iter=180,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad();loss=(W*F.softplus(-sign*(base+X@v+b))).sum()+.01*v.square().sum()+.0001*b.square().sum()
        loss.backward();return loss
    opt.step(closure)
    w=v.detach().numpy()/std;bias=b.item()-mean@w
    return w,bias
def metric(logits):
    p=logits.argmax(1);return dict(n=len(p),kind_correct=int((p==y).sum()),true_hold=int(((p==4)&(y==4)).sum()),false_hold=int(((p==4)&(y!=4)).sum()),pre_false=int(((p==4)&(ph=='pre')).sum()),post_false=int(((p==4)&(ph=='post')).sum()))
cv=z.copy(); folds=[]
for f in range(5):
    val=np.isin(ep,ids[f::5]);w,b=fit(~val);cv[val,4]+=ctx[val]@w+b;folds.append(ids[f::5].tolist())
w,b=fit(np.ones(len(ep),dtype=bool));q=z.copy();q[:,4]+=ctx@w+b
res=dict(base=metric(z),episode_folds=folds,fold_predictions=metric(cv),all20_fit=metric(q),note='Fold separation applies to the head update only: original checkpoint saw all 20 episodes.')
orig=J/'candidate/qpos.pt';net,_=load_checkpoint(orig,'cpu');before={k:v.clone() for k,v in net.state_dict().items()};n=317+net.member_width;j=2*n+4
with torch.no_grad():
    net.discrete.weight[j]+=torch.tensor(w);net.discrete.bias[j]+=b
    got=net.heads(torch.tensor(ctx,dtype=torch.float32))[0][:,2].numpy()
    assert np.allclose(got,q,atol=.001)
for k,p in net.state_dict().items():
    if k in ('discrete.weight','discrete.bias'):assert torch.equal(p[:j],before[k][:j]) and torch.equal(p[j+1:],before[k][j+1:])
    else:assert torch.equal(p,before[k])
save_checkpoint(J/'trained.pt',net,dict(parent_sha256=hashlib.sha256(orig.read_bytes()).hexdigest(),intervention='only the existing t=2 hold row; no rule, no additional inputs',audit=res))
res['weight_sha256']=hashlib.sha256((J/'trained.pt').read_bytes()).hexdigest()
(J/'fit.json').write_text(json.dumps(res,indent=2));print(res)

