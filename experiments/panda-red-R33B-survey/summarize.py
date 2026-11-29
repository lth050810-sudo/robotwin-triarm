"""Summarise independent teacher windows and verify the replayed public sensor data."""
import json
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from geometry_audit import HERE, ROOT, R32, visible_surfaces, cube_fit, read

sys.path.insert(0,str(ROOT/"panda-rgbd-R30D"))
from sensor import project

def percentiles(values):
    return np.percentile(values,[0,25,50,75,100]).tolist()


def training():
    groups=read(HERE/"sensor.json")
    result={}
    for phase in ("move","begin"):
        subset=[g["frames"][str(i)] for g in groups for i,p in g["windows"] if p==phase]
        result[phase]=dict(n=len(subset),gap_mm=percentiles([f["gap_mm"] for f in subset]),
                           xy_mm=percentiles([f["xy_mm"] for f in subset]),
                           under_1mm=sum(f["gap_mm"]<=1 for f in subset),
                           high_30_to_40=sum(30<=f["gap_mm"]<=40 for f in subset),
                           offset_40_to_70=sum(40<=f["xy_mm"]<=70 for f in subset),
                           both_complete=sum(all(b["full_fit_inside"] for b in f["blocks"].values()) for f in subset))
    counts=Counter()
    for cache in sorted((R32/"cache").glob("*.json")):
        episode=read(cache)
        folder=R32/episode["folder"]
        available={int(p.stem.split("-")[1]) for p in folder.glob("frame-*.npz")}
        for i in available:
            if not {i-2,i-1}.issubset(available):
                continue
            rec=read(folder/"decisions"/f"decision-{i:06}.json")
            obs=read(folder/"decisions"/f"decision-{i:06}-request.json")["observation"]
            c=obs["contact"]
            if c["pending"] is None and [c["states"][f"arm_{j}"] for j in range(3)]==["FREE","HELD","HELD"] and rec["returned_accepted"]:
                if rec["payload"]["kind"]=="move":
                    counts["full_move" if cache.stem.startswith("full") else "blue_pool_move"]+=1
                elif any(a["op"]=="begin_release" and a["arm"]=="arm_1" for a in rec["payload"].get("requests",[])):
                    counts["red_begin"]+=1
    result["all_complete_accepted_in_red_state"]=counts
    return result


def probe():
    native=ROOT/"panda-public-R33A-TF/combined-2026112202"
    root=HERE/"sensor-replay"
    prior=read(ROOT/"panda-public-R33A-TF/closed-loop.json")["2026112202"]["summary"]
    old={r["event"]:r for r in prior["decisions"]}
    result={}
    for ck in read(root/"checks.json"):
        if "pixel_and_state_match" not in ck:
            continue
        i=ck["event"]
        goal=np.array(ck["goal"])
        with np.load(root/f"frame-{i}.npz") as depth,np.load(root/f"rgb-{i}.npz") as rgb:
            g=project(depth,goal)
            archive=np.load(native/"grids"/f"{i}.npy")
            equal=np.array_equal(g,archive)
            views=visible_surfaces(rgb,depth,goal)
            fits={k:cube_fit(v,on_table=(k=="blue")) for k,v in views.items()}
        r,b=fits["red"],fits["blue"]
        result[i]=dict(step=ck["step"],match_rgb_state=all(ck["pixel_and_state_match"].values()),
                       match_grid=equal,max_grid_delta=float(abs(g-archive).max()),
                       blocks=fits,sensor_gap_mm=r["low"][2]-b["high"][2],
                       sensor_xy_mm=float(np.linalg.norm(np.array(b["center"][:2])-r["center"][:2])),
                       archived_gap_mm=old[i]["gaps_mm"][1],archived_xy_mm=old[i]["errors_xy_mm"][1])
    return result


if __name__=="__main__":
    result=dict(training=training(),closed_loop_sensors=probe())
    (HERE/"summary.json").write_text(json.dumps(result,indent=2))
