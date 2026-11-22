"""Continue the frozen R10 learner with old, displaced, and on-policy demonstrations."""
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
from protocol import A,B,J,read,sha
sys.path[:0]=[str(A/"src"),str(A/"upstream")]
from policy.robofactory_dp_panda.train import load_checkpoint,save_checkpoint
from policy.robofactory_dp_panda.observation import CAMERAS,encode_observation

recipe=read(J/"protocol.json")
np.random.seed(recipe["seed"]);random.seed(recipe["seed"]);torch.manual_seed(recipe["seed"])
torch.set_num_threads(3)
parent=B/"panda-blue-correction-R10/trained.pt"
parent_hash=sha(parent)
assert parent_hash==recipe["weights"]["../panda-blue-correction-R10/trained.pt"]
net,_=load_checkpoint(parent,"cuda")
cache_path=B/"panda-learn-20261120-R1/teacher-cache.npz"
with np.load(cache_path) as z:
    cache={k:z[k] for k in ("ep","i","ctx")}
keys=("kind","members","support","duration","copy_pose","copy_grip","continuous","continuous_valid")
values={k:[] for k in (*keys,"ctx","valid")}
groups=[];hashes={}
datasets=(B/"panda-teacher20-20261117-9qr3up_n/data20/manifest.json",
          B/"panda-blue-correction-R10/dataset.json",J/"dataset.json")
for group,path in enumerate(datasets):
    ids=[];groups.append(ids);hashes[str(path)]=sha(path)
    for ep in read(path)["episodes"]:
        if ep["split"]!="train":continue
        records=ep["records"]
        if group==0:
            positions=np.flatnonzero(cache["ep"]==ep["id"])
            assert np.array_equal(cache["i"][positions],np.arange(len(records)))
        else:
            frames=[]
            for r in records:
                p=path.parent/Path(r["observation_file"]);assert sha(p)==r["observation_sha256"]
                with np.load(p) as a:
                    obs=dict(r["observation"],images={k:a[k] for k in CAMERAS},ee=a["ee"],state=a["state"],control_target=a["control_target"])
                    frames.append(encode_observation(obs,True,"matrix6d"))
        for i,row in enumerate(records):
            if not row["positive_label"]:continue
            window=np.arange(i-2,i+6);bounded=window.clip(0,len(records)-1)
            if group==0:ctx=cache["ctx"][positions[i]]
            else:
                hist={k:torch.from_numpy(np.stack([frames[j][k] for j in bounded[:3]])[None]).cuda() for k in frames[0]}
                with torch.no_grad():ctx=net.features(hist)[0].cpu().numpy()
            ids.append(len(values["ctx"]));values["ctx"].append(ctx)
            values["valid"].append([0<=j<len(records) and records[idx]["positive_label"] for j,idx in zip(window,bounded)])
            for k in keys:values[k].append([records[idx]["label"][k] for idx in bounded])
batch={k:torch.from_numpy(np.asarray(v)).cuda() for k,v in values.items()}
net.features=lambda obs:obs["ctx"]
net.requires_grad_(False);net.discrete.requires_grad_(True);net.unet.requires_grad_(True)
mask=torch.zeros_like(net.discrete.bias).reshape(8,-1);mask[2,:19]=1
net.discrete.weight.register_hook(lambda g:g*mask.reshape(-1,1))
net.discrete.bias.register_hook(lambda g:g*mask.flatten())
opt=torch.optim.Adam([dict(params=net.discrete.parameters(),lr=recipe["discrete_lr"]),
                      dict(params=net.unet.parameters(),lr=recipe["diffusion_lr"])])
sizes=[recipe[k] for k in ("batch_original","batch_prior_corrections","batch_onpolicy")]
losses=[]
for step in range(1,recipe["steps"]+1):
    picks=np.concatenate([np.random.choice(g,n) for g,n in zip(groups,sizes)])
    x={k:v[picks] for k,v in batch.items() if k!="ctx"};x["obs"]={"ctx":batch["ctx"][picks]}
    opt.zero_grad();loss=net.compute_loss(x)["total"];assert torch.isfinite(loss)
    loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
    if step==1 or step%100==0:
        losses.append([step,float(loss.detach())]);print(losses[-1],flush=True)
meta=dict(parent_sha256=parent_hash,protocol_sha256=sha(J/"protocol.json"),
          datasets=hashes,seed=42,steps=recipe["steps"],counts=list(map(len,groups)),batch=sizes,losses=losses)
save_checkpoint(J/"trained.pt",net,meta)
(J/"training.json").write_text(json.dumps(dict(meta,weights=sha(J/"trained.pt")),indent=2))
