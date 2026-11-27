"""Build a common feature archive from admitted new physical trajectories."""
import sys
import hashlib
from pathlib import Path
import numpy as np
import torch
from inventory import B,J,read,save
C=B/"panda-rgbd-R30BC"
sys.path.insert(0,str(C))
from geometry import extract,CAMS,metric
from clean_baseline import clean,heads,prior,encode_observation,feedback_vector
import study
sys.path.insert(0,str(B/"panda-continue-R31"))
import readout
from policy.robofactory_dp_panda.codec import encode_payload

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

@torch.inference_mode()
def prepare():
    paths=[B/"panda-takeover-R26/trained.pt", B/"panda-rgbd-R30D/fusion.pt", B/"panda-continue-R31/readout.json"]
    hashes=[sha(p) for p in paths]
    assert hashes[:2]==[read(B/"panda-takeover-R26/training.json")["weights"],read(B/"panda-rgbd-R30D/deployment.json")["sha256"]]
    net=prior.load_checkpoint(paths[0],"cuda")[0].eval()
    fusion=study.Residual().eval()
    fusion.load_state_dict(torch.load(paths[1],map_location="cpu",weights_only=True))
    readout_weights=read(paths[2])
    z0=read(B/"panda-depth-pilot-R30/metrics.json")["z_reference_world_mm"]
    dest=J/"cache"
    dest.mkdir(exist_ok=True)
    for case in read(J/"inventory.json"):
        out=dest/case["name"]
        if out.with_suffix(".npz").exists():
            continue
        admitted=[p.parent for p in sorted(J.glob(case["name"]+"-a*/verdict.json")) if read(p)["passed"]]
        if not admitted:
            continue
        folder,=admitted
        d=folder/"decisions"
        def row(i):
            return read(d/f"decision-{i:06}.json")
        def public(i):
            return clean(read(d/f"decision-{i:06}-request.json")["observation"])
        fs,grids,overlap,records={},{},{},[]
        goals=sorted(map(int,case["goals"]))
        for i in sorted({j for ev in goals for j in range(ev-2,ev+1)}):
            o=public(i)
            with np.load(d/f"decision-{i:06}.npz") as rgb:
                enc=encode_observation(dict(o,images={k:rgb[k] for k in CAMS},state=rgb["state"],
                                            ee=rgb["ee"],control_target=rgb["control_target"]),True,"matrix6d")
            assert enc["low"][-3]==0 and row(i)["observation_step"]==o["sim_step"]
            fs[i]=enc
            g,s,ov=extract(folder/f"frame-{i}.npz",folder/f"empty-{i}.npz",o["goal_xy_m"],z0)
            assert np.isfinite(g).all() and sum(s.values())>0
            grids[i]=g
            for key,v in ov.items():
                overlap.setdefault(key,[]).extend(v)
        window=[]
        for i in goals:
            frames=[fs[t] for t in range(i-2,i+1)]
            assert feedback_vector(public(i-3))[-1]==0
            inputs={k:torch.from_numpy(np.stack([f[k] for f in frames])).cuda() for k in frames[0]}
            inputs["low"]=(inputs["low"]-net.low_center)/net.low_scale
            hist=heads.History()
            for j in range(max(0,i-8),i):
                r=row(j)
                hist.append(*heads.fields(r["payload"]),r["feedback"])
            scores=prior.logits(net,net.encoder(inputs),hist.vector())
            xyz=np.stack([grids[j] for j in range(i-2,i+1)])
            base=np.array(scores["selected"],np.float32)
            base[study.COL]+=fusion.out(fusion.encoder(torch.from_numpy(xyz[None])))[0].numpy()
            o=public(i)
            cond=readout.features(o)
            final=readout.apply(base,cond,np.array(readout_weights["weights"]),readout_weights["bias"])
            l=encode_payload(row(i)["payload"])
            def mask(v):
                return sum(1<<a for a,b in enumerate(v) if b)
            arm,phase=case["goals"][str(i)]
            records.append(dict(source=case["name"],seed=case["seed"],arm=arm,phase=phase,event=i,
                                kind=l["kind"],member=mask(l["members"]),support=mask(l["support"]),
                                ticks=l["duration"],estimated_ticks=scores["ticks"],pending=cond[:9].tolist(),
                                action=final.tolist(),m=scores["member_logits"],s=scores["support_logits"]))
            window.append(xyz)
        save(out.with_suffix(".json"),dict(records=records,weights=hashes,folder=folder.name,
                                          frames=len(grids),overlap={k:metric(v) for k,v in overlap.items()}))
        with out.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f,xyz=np.stack(window))
        out.with_suffix(".tmp").replace(out.with_suffix(".npz"))
        print(case["name"],len(records),flush=True)
if __name__=="__main__":
    prepare()
