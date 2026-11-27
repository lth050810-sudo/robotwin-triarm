"""Reconstruct only the original C folds, verify their archived predictions, then score five frozen R30D inputs."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch

J=Path(__file__).resolve().parent
C=J.parent/"panda-rgbd-R30BC"
D=J.parent/"panda-rgbd-R30D"
sys.path.insert(0,str(C))
import study

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    hashes=read(D/"deployment.json")["files"]
    for name in ["study.py","dataset.json","xyz-grid.npy","results.json"]:
        assert sha(C/name)==hashes[name]
    archive=read(C/"results.json")
    meta=read(C/"dataset.json")
    layouts=np.repeat([r["layout"] for r in meta],2)
    x=torch.from_numpy(np.load(C/"xyz-grid.npy")).cuda()
    y=torch.tensor([[r["move_kind"],6] for r in meta],device="cuda").flatten()
    members=torch.tensor([7,1]*len(meta),device="cuda")
    expected={r["idx"]:r["decisions"] for r in archive["per_pair"]["XYZ"]}
    models=[]
    checks={}
    for layout in sorted(set(layouts)):
        tr=np.flatnonzero(layouts!=layout)
        te=np.flatnonzero(layouts==layout)
        net,_=study.fit("XYZ",x,None,tr,y,members,layouts)
        with torch.no_grad():
            pred=study.predictions(net(x[te])).reshape(-1,2,2)
        for i,row in zip(te[::2]//2,pred):
            assert np.array_equal(row,expected[meta[i]["idx"]])
        seed=meta[te[0]//2]["seed"]
        folder=J/"reconstructed-folds"
        folder.mkdir(exist_ok=True)
        checkpoint=folder/f"omit-{seed}.pt"
        if not checkpoint.exists():
            torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},checkpoint)
        saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
        assert all(torch.equal(saved[k],v.detach().cpu()) for k,v in net.state_dict().items())
        models.append((seed,net))
        checks[str(seed)]=dict(matched=len(te),fold_weights_sha256=hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in net.state_dict().values())).hexdigest())
    assert sum(v["matched"] for v in checks.values())==56
    tests={}
    for seed,t in [(2026112201,37),(2026112201,39),(2026112201,40),(2026112202,38),(2026112202,39)]:
        sub=D/f"R30-{seed}"/"grids"
        paths=[sub/f"{i}.npy" for i in range(t-2,t+1)]
        a=torch.from_numpy(np.stack([np.load(p) for p in paths])[None]).cuda()
        assert a.shape==(1,3,5,16,16)
        rows=[]
        for fold,net in models:
            with torch.no_grad():
                s=net(a)
                k,m=study.predictions(s)[0].tolist()
            rows.append(dict(omitted_seed=fold,kind=k,members=m,kind_logits=s[0,:8].tolist(),member_logits=s[0,8:].tolist()))
        tests[f"{seed}:{t}"]=dict(grid_sha256=[sha(p) for p in paths],folds=rows)
    (J/"xyz.json").write_text(json.dumps(dict(checks=checks,tests=tests,frozen_head_sha256=sha(C/"frozen-head.npz")),indent=2)+"\n")

if __name__=="__main__":main()
