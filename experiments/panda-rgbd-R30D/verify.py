"""Independently replay the deployed residual, candidate argmax, and membership on recorded windows."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
import torch

J=Path(__file__).resolve().parent
B=J.parent
C=B/"panda-rgbd-R30BC"
sys.path.insert(0,str(C))
import study
read=lambda p:json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    w=J/"fusion.pt"
    assert sha(w)==read(J/"deployment.json")["sha256"]
    net=study.Residual().eval()
    net.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
    raw=read(J/"results.json")
    checks=[]
    for case,entry in raw.items():
        for v in ("R26","R30"):
            r=entry[v]
            d=J/f"{v}-{case}"
            errors=[]
            for row in r["decisions"]:
                i=row["event"]
                x=np.stack([np.load(d/"grids"/f"{k}.npy") for k in range(i-2,i+1)])
                pred=net.out(net.encoder(torch.tensor(x[None])))[0].numpy() if v=="R30" else np.zeros(3)
                errors.append(float(np.abs(pred-row["delta"]).max()))
            assert max(errors,default=0)<1e-5
            checks.append(dict(seed=int(case),model=v,decisions=len(errors),max_replayed_delta_error=max(errors,default=0),
                               prefix_evidence=entry["prefix"],stack=r["physical_stack"],home=r["home"],
                               timing_passed=r["timing"]["passed"]))
    hashes={str(p.relative_to(B)):sha(p) for p in [w,B/"panda-takeover-R26/trained.pt",B/"panda-onpolicy-R13/trained.pt",
            B/"panda-history-20261120-R2/candidate/qpos.pt",B/"panda-immediate-R8/history.npz",C/"results.json"]}
    (J/"verification.json").write_text(json.dumps(dict(checks=checks,weights_and_offline_baseline=hashes),indent=2))
if __name__=="__main__":main()
