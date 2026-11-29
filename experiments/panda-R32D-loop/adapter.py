from pathlib import Path
import sys
import torch
import numpy as np
J=Path(__file__).resolve().parent
sys.path.insert(0,str(J.parent/"panda-members-R32"))
from ablate import Correction
class Deployed:
    def __init__(self):
        self.heads=[]
        for group,width in (("C",8),("D",3)):
            ck=torch.load(J/"full"/f"all-{group}.pt",weights_only=True,map_location="cpu")
            net=Correction(width).eval()
            net.load_state_dict(ck["model"])
            self.heads.append(net)
            self.mean,self.std=ck["mean"],ck["std"]
    @torch.inference_mode()
    def update(self,out,index,pred,audit):
        seq=np.stack([np.load(out/"grids"/f"{i}.npy") for i in range(index-2,index+1)])
        geo=(torch.from_numpy(seq).reshape(1,15,16,16)-self.mean)/self.std
        action=torch.tensor(audit["selection_logits"])[None]
        pending=torch.from_numpy(np.load(out/"grids"/f"{index}.feedback.npy")[:9]).float()[None]
        cond=torch.cat((action/10,pending),1)
        base=torch.tensor(audit["member_logits"])[None]
        m=base+self.heads[0](geo,torch.cat((cond,torch.zeros_like(base)),1))
        s=torch.tensor(audit["support_logits"])[None]+self.heads[1](torch.zeros_like(geo),torch.cat((cond,m/10),1))
        k=int(pred["kind"])
        assert k==int(action.argmax())
        mask=int(m[0,int(k>=2):].argmax())+int(k>=2)
        members=np.array([bool(mask&(1<<j)) for j in range(3)])
        pred.update(members=members,support=(s[0].numpy()>0)&members)
        audit.update(d_member=m[0].tolist(),d_support=s[0].tolist())
