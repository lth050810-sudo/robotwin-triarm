"""Validate attempts and build disjoint geometry, R26 and audit files for offline scoring."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch
from geometry import CAMS,J,extract,metric
from clean_baseline import clean,heads,prior,feedback_vector,encode_observation

B = J.parent
read = prior.read

def save(name,data):
    (J/name).write_text(json.dumps(data,indent=2)+"\n")

@torch.inference_mode()
def main():
    pairs = read(B/"panda-adjacent-R28/pairs.json")["admitted"]
    weights = B/"panda-takeover-R26/trained.pt"
    assert prior.sha(weights)==read(B/"panda-takeover-R26/training.json")["weights"]
    net = prior.load_checkpoint(weights,"cuda")[0].eval()
    z0 = read(B/"panda-depth-pilot-R30/metrics.json")["z_reference_world_mm"]
    ctx, scores, grids, manifest, members = [], [], [], [], []
    ledger, audit, public = [],{},defaultdict(list)
    protocol = read(B/"panda-onpolicy-R13/protocol.json")
    for idx,p in enumerate(pairs):
        assert p["layout"] in protocol["old_layout_ids"] and p["layout"] not in protocol["held_out"]
        folders = sorted(J.glob(f"pair-{idx:02}-a*"))
        attempts = [read(f/"verdict.json") for f in folders]
        assert attempts and all(r["idx"]==idx and r["source"]==p["name"] for r in attempts)
        ledger.append(attempts)
        passed = [d for d,r in zip(folders,attempts) if r["passed"]]
        if not passed:
            continue
        d, = passed
        verdict = read(d/"verdict.json")
        rows = heads.rows(d)
        cache = {}
        move,rel=p["events"]
        g = verdict["geometry"]
        for i in range(move-2,rel+1):
            stem=d/"decisions"/heads.tag(i)
            obs=read(stem.with_name(stem.name+"-request.json"))["observation"]
            with np.load(d/f"frame-{i}.npz") as a,np.load(stem.with_suffix(".npz")) as b:
                assert all(np.array_equal(a[c+"_rgb"],b[c]) for c in CAMS)
            arr,sizes,overlaps=extract(d/f"frame-{i}.npz",d/f"empty-{i}.npz",obs["goal_xy_m"],z0)
            cache[i]=arr
            audit[f"{idx}/{i}"]=dict(roi_points=sizes,overlap={k:metric(v) for k,v in overlaps.items()})
            for k,v in overlaps.items():
                public[k].extend(v)
        for i in p["events"]:
            stem=d/"decisions"/heads.tag(i-3)
            lag=clean(read(stem.with_name(stem.name+"-request.json"))["observation"])
            assert feedback_vector(lag)[-1]==0
            frames=[]
            for t in range(i-2,i+1):
                stem=d/"decisions"/heads.tag(t)
                o=clean(read(stem.with_name(stem.name+"-request.json"))["observation"])
                with np.load(stem.with_suffix(".npz")) as b:
                    enc=encode_observation(dict(o,images={c:b[c] for c in CAMS},ee=b["ee"],state=b["state"],control_target=b["control_target"]),True,"matrix6d")
                assert enc["low"][-3]==0
                frames.append(enc)
            ins={k:torch.from_numpy(np.stack([r[k] for r in frames])).cuda() for k in frames[0]}
            ins["low"]=(ins["low"]-net.low_center)/net.low_scale
            z=net.encoder(ins)
            hist=heads.History()
            for row in rows[i-8:i]:
                hist.append(*heads.fields(row["payload"]),row["feedback"])
            s=prior.logits(net,z,hist.vector())
            ctx.append(net.context(z.reshape(1,-1))[0].cpu().numpy())
            scores.append(s["selected"]+s["member_logits"])
            members.append(sum(1<<j for j,on in enumerate(s["members"]) if on))
            grids.append(np.stack([cache[t] for t in range(i-2,i+1)]))
        manifest.append(dict(idx=idx,source=p["name"],layout=p["layout"],seed=verdict["layout_seed"],
                             events=p["events"],move_kind=p["move_kind"],folder=d.name,
                             start=g[str(move)],arrival=g[str(rel)],stable_end=verdict["stable_end"]))
    assert len(pairs)==28 and len(set(p["layout"] for p in pairs))==7
    save("ledger.json",ledger)
    save("dataset.json",manifest)
    save("sensor-audit.json",dict(z0=z0,by_frame=audit,pooled={k:metric(v) for k,v in public.items()}))
    np.save(J/"xyz-grid.npy",np.stack(grids))
    np.savez(J/"r26.npz",ctx=ctx,scores=np.float32(scores),decoded=members)
    stride=317+net.member_width
    start=2*stride
    np.savez(J/"frozen-head.npz",w=net.discrete.weight[start:start+16].cpu().numpy(),b=net.discrete.bias[start:start+16].cpu().numpy(),
             hold_w=heads.w[:256],hold_b=heads.b)
    print(len(manifest),Counter(p["seed"] for p in manifest), flush=True)

if __name__=="__main__":
    main()
