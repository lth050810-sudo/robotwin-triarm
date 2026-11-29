"""Match the deployed per-request adapter to batch reference inference on all 287 inputs."""
import tempfile
from pathlib import Path
import torch
import numpy as np
from adapter import Deployed,J
from inventory import read,save
R=J.parent/"panda-members-R32"
@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    live=Deployed()
    count=0; error=0.
    with tempfile.TemporaryDirectory() as temp:
        out=Path(temp);(out/"grids").mkdir()
        for case in read(R/"inventory.json"):
            src=R/"cache"/case["name"]
            rows=read(src.with_suffix(".json"))["records"]
            with np.load(src.with_suffix(".npz")) as data:seq=data["xyz"]
            geo=(torch.from_numpy(seq).flatten(1,2)-live.mean)/live.std
            mat=lambda k:torch.tensor([r[k] for r in rows],dtype=torch.float32)
            fixed=torch.cat((mat("action")/10,mat("pending")),1)
            m=mat("m")+live.heads[0](geo,torch.cat((fixed,torch.zeros_like(mat("m"))),1))
            s=mat("s")+live.heads[1](torch.zeros_like(geo),torch.cat((fixed,m/10),1))
            for i,r in enumerate(rows):
                for t in range(3):np.save(out/"grids"/f"{t}.npy",seq[i,t])
                np.save(out/"grids/2.feedback.npy",r["pending"])
                k=int(np.argmax(r["action"]))
                pred=dict(kind=k)
                h=dict(selection_logits=r["action"],member_logits=r["m"],support_logits=r["s"])
                live.update(out,2,pred,h)
                mask=int(m[i,int(k>=2):].argmax())+int(k>=2)
                members=np.array([bool(mask&(1<<j)) for j in range(3)])
                assert np.array_equal(pred["members"],members) and np.array_equal(pred["support"],members&(s[i].numpy()>0))
                error=max(error,float(abs(m[i].numpy()-h["d_member"]).max()),float(abs(s[i].numpy()-h["d_support"]).max()))
                count+=1
    assert count==287 and error<.0002
    save(J/"deployment-check.json",dict(n=count,max_logit_error=error))
if __name__=="__main__":main()
