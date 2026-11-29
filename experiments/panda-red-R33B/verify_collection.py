"""Verify archived causal windows and public requests independently of fitting."""
import hashlib
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"panda-red-R33B-survey"))
from geometry_audit import CAMS, cube_fit, visible_surfaces

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inspect_case(d, v):
    group=v["category"]
    ds=d/"decisions"
    selected=v["events"]
    designated,=[e["event"] for e in selected if e.get("designated")]
    grouped={e["phase"]:[] for e in selected}
    for e in selected:
        grouped[e["phase"]].append(e["event"])
    begins=grouped["begin"]
    assert len(begins)==1
    start=begins[0]
    assert designated<start and grouped["p100"]==[start+1] and grouped["p200"]==[start+2]
    targets=sorted({j for e in selected for j in range(e["event"]-2,e["event"]+1)})
    digest=hashlib.sha256()
    for j in targets:
        base=f"decision-{j:06}"
        request=read(ds/f"{base}-request.json")["observation"]
        sensor=read(d/f"sensor-{j}.json")
        assert sensor["event"]==j and sensor["sim_step"]==request["sim_step"] and sensor["sim_time"]==request["sim_time"]
        rgb_path=ds/f"{base}.npz"
        depth_path=d/f"frame-{j}.npz"
        with np.load(rgb_path,allow_pickle=False) as rgb,np.load(depth_path,allow_pickle=False) as depth:
            for cam in CAMS:
                image=rgb[cam]
                z=depth[cam+"_depth"]
                valid=depth[cam+"_valid"]
                assert image.dtype==np.uint8 and image.shape[:2]==z.shape==valid.shape
                assert z.dtype==np.float32 and valid.dtype==bool and np.isfinite(z[valid]).all() and (z[valid]>0).all()
                k,extr=depth[cam+"_K"],depth[cam+"_E"]
                assert k.shape==(3,3) and extr.shape==(3,4) and np.isfinite(extr).all() and k[0,0]>0 and k[1,1]>0
            if j==designated:
                views=visible_surfaces(rgb,depth,np.array(request["goal_xy_m"]))
                r=cube_fit(views["red"])
                b=cube_fit(views["blue"],on_table=True)
                delta=np.array(r["center"][:2])-b["center"][:2]
                gap=float(r["low"][2]-b["high"][2])
                xy=float(np.linalg.norm(delta))
        digest.update(f"{j}:{sha(rgb_path)}:{sha(depth_path)}:{sha(ds/(base+'-request.json'))}\n".encode())
    for e in selected:
        i=e["event"]
        r=read(ds/f"decision-{i:06}.json")
        p=r["payload"]
        assert r["returned_accepted"] and r["feedback"]["executed_steps"]>0
        if e["phase"] in ("begin","p100","p200"):
            item,=p["requests"]
            assert item["arm"]=="arm_1" and item["op"]==("begin_release" if i==start else "continue_release")
            assert item["support"]=="block_0" and p["duration_steps"]==100
            before=read(ds/f"decision-{i:06}-request.json")["observation"]["contact"]["pending"]
            if i==start:
                assert before is None
            else:
                assert before["kind"]=="release" and before["arms"]==["arm_1"] and before["cursor"]==100*(i-start)
        elif e["phase"]=="move":
            assert p["kind"]=="move" and {x["arm"] for x in p["holding"]}=={"arm_1","arm_2"}
    assert not read(ds/f"decision-{start+2:06}.json")["feedback"]["policy_contact"]["pending"]
    with gzip.open(d/"stable-evidence.json.gz","rt") as stream:
        physical=json.load(stream)
    last=None
    best=streak=0
    for frame in physical:
        vel=np.array(frame["velocities"])
        stable=(frame["states"]==["FREE","FREE","HELD"] and abs(frame["gap_mm"])<=1
                and abs(frame["blue_gap_mm"])<=1 and frame["xy_mm"]<25
                and (np.linalg.norm(vel[:,:3],axis=1)<.005).all()
                and (np.linalg.norm(vel[:,3:],axis=1)<.1).all())
        assert stable==frame["stable"]
        streak=(streak+1 if last==frame["step"]-1 else 1) if stable else 0
        best=max(streak,best)
        last=frame["step"]
    assert best==v["red_on_blue_stable_steps"] and best>=100
    audit=v["checkpoint_physics"]
    if group=="xy":
        assert abs(audit["gap_mm"])<=2 and 40<=audit["xy_mm"]<=70
    else:
        assert 25<=audit["gap_mm"]<=50 and audit["xy_mm"]<=10
    return dict(seed=v["seed"],category=group,run=d.name,designated=designated,start=start,events=len(selected),
                phase_counts=dict(Counter(e["phase"] for e in selected)),frames=len(targets),
                sensor_gap_mm=gap,sensor_xy_mm=xy,phys_gap_mm=audit["gap_mm"],phys_xy_mm=audit["xy_mm"],
                red_stable_steps=best,raw_window_sha256=digest.hexdigest())

def main():
    admissions=[]
    failures=[]
    for p in sorted(HERE.glob("red-*-a*/verdict.json")):
        v=read(p)
        if v["passed"]:
            admissions.append(inspect_case(p.parent,v))
        else:
            failures.append(dict(folder=p.parent.name,error=str(v.get("error","")).strip().splitlines()[-1:]))
    keys={(a["seed"],a["category"]) for a in admissions}
    expected={(s,c) for s in read(HERE/"protocol.json")["training_layouts"] for c in ("height","xy")}
    assert keys==expected and len(admissions)==14
    summary=dict(accepted=admissions,failed_attempts=failures)
    (HERE/"collection-verification.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("Verified",len(admissions),"admissions across",len(expected)//2,"layouts;",len(failures),"failed attempts retained")

if __name__=="__main__":
    main()
