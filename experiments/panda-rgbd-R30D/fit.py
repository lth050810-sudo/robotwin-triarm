"""Refit the gated residual on the 28 training pairs, once, before any held-out rollout."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch

J=Path(__file__).resolve().parent
C=J.parent/"panda-rgbd-R30BC"
sys.path.insert(0,str(C))
import study

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    assert json.loads((C/"results.json").read_text())["eligible"]
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    data=json.loads((C/"dataset.json").read_text())
    layouts=np.repeat([r["layout"] for r in data],2)
    assert len(data)==28 and len(set(layouts))==7
    x=torch.tensor(np.load(C/"xyz-grid.npy"),device="cuda")
    with np.load(C/"r26.npz") as f:
        base=torch.tensor(f["scores"],device="cuda")
    y=torch.tensor([[r["move_kind"],6] for r in data],device="cuda").flatten()
    m=torch.tensor([7,1]*len(data),device="cuda")
    net,_=study.fit("fusion",x,base,np.arange(len(y)),y,m,layouts)
    with torch.no_grad():
        s,delta=net(x,base)
        weights=J/"fusion.pt"
        assert not weights.exists()
        torch.save(net.cpu().state_dict(),weights)
        runtime=study.Residual().eval()
        runtime.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
        single=torch.cat([runtime.out(runtime.encoder(a[None].cpu())) for a in x])
        diff=float((single-delta.cpu()).abs().max())
        chk=base.cpu().clone()
        chk[:,study.COL]+=single
        assert diff<.0002 and torch.equal(chk.argmax(1),s.cpu().argmax(1)) and torch.equal(chk[:,:8].argmax(1),s.cpu()[:,:8].argmax(1))
        result=dict(sha256=sha(weights),training_pairs=len(data),layouts=sorted(set(layouts)),
                    cpu_single_window_max_logit_error=diff,files={name:sha(C/name) for name in ("study.py","dataset.json","xyz-grid.npy","r26.npz","results.json")})
        (J/"deployment.json").write_text(json.dumps(result,indent=2))
        print(result)
if __name__=="__main__":main()
