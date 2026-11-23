"""Locate the first recorded physical and drive discrepancies without resampling trajectories."""
import gzip
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

J=Path(__file__).resolve().parent
B=J.parent
sys.path.insert(0,str(B/"dp20-red-6iUIzN"))
from audit import stream

def read(p):
    return json.loads(p.read_text())

def channels(f):
    arms=f["arm_feedback"]
    return {k:np.array(x) for k,x in dict(
        target=[a["tracking"]["target"] for a in arms],
        jaw_target=[a["targets"] for a in f["jaws"]],
        qpos=[a["qpos"] for a in arms],qvel=[a["qvel"] for a in arms],
        blue_pose=f["poses"][0],blue_velocity=f["velocities"][0],
        other_poses=f["poses"][1:],other_velocities=f["velocities"][1:]).items()}

def compare_trace(a,b):
    rows=[]
    for f,g in zip(a,b):
        assert f["step"]==g["step"]
        aa,bb=channels(f),channels(g)
        item={"step":f["step"]}
        for k in aa:item[k]=float(np.abs(aa[k]-bb[k]).max())
        rows.append(item)
    first={k:next((r for r in rows if r[k]>0),None) for k in channels(a[0])}
    return dict(first=first,by_step=rows)

def stats(a,b):
    if a.shape!=b.shape:return dict(shape_a=list(a.shape),shape_b=list(b.shape))
    delta=abs(a-b)
    ix=np.argwhere(delta!=0)
    return dict(first=ix[0].tolist() if len(ix) else None,max=float(delta.max()),shape=list(a.shape))

def main():
    ref=B/"panda-takeover-R26/native-1/retest"
    original=list(stream(ref,8494,8606))
    assert [r["step"] for r in original]==list(range(8494,8607))
    runs={};plans={}; frames={"original":original}
    for rep in "cd":
        d=J/("native-1-"+rep)
        with gzip.open(d/"event43.json.gz","rt") as f:fs=json.load(f)
        frames[rep]=fs
        plans[rep]=dict(np.load(d/"plans.npz"))
        receipts=read(d/"alignment.json")
        calls=read(d/"support.json")
        runs[rep]=dict(input=read(d/"inputs.json"),end=receipts[-1],receipt43=receipts[43],
            support_errors=[s for s in calls if "error" in s],
            pre43_matches=all(not max(r["max_diff"].values()) and r["public_equal"] for r in receipts[:44]))
    result=dict(runs=runs,trace={k:compare_trace(original,frames[k]) for k in "cd"},
                c_vs_d=compare_trace(frames["c"],frames["d"]),
                plans={k:stats(plans["c"][k],plans["d"][k]) for k in plans["c"]})
    s={}
    for k,fs in frames.items():
        s[k]=[]
        for f in fs:
            if f["step"]<8599:continue
            x=(f["samples"][0] or {}).get("support_sample") or {}
            s[k].append(dict(step=f["step"],vz=f["velocities"][0][2],near=x.get("near_contact"),
                actual=x.get("actual_contact"),sample_step=x.get("step"),min_sep=min((v["separation"] for v in x.get("points",[])),default=None)))
    result["threshold_window"]=s
    receipts={}
    for label,d in dict(original=ref,a=B/"panda-depth-pilot-R30/native-1-a",b=B/"panda-depth-pilot-R30/native-1-b",
                        c=J/"native-1-c",d=J/"native-1-d").items():
        r=read(d/"decisions/decision-000043.json");p=r["feedback"].get("execution",{}).get("preflight",{})
        receipts[label]=dict(input_sha=p.get("input_sha256"),steps=r["feedback"]["executed_steps"],end=r["end_step"],
                             detail=r["feedback"].get("detail"),accepted=r["returned_accepted"])
    result["historical_and_replay"]=receipts
    ctrl=J/"fixed-input"
    evidence=read(ctrl/"results.json")
    for i in (1,2):
        with np.load(ctrl/"plan-0.npz") as first,np.load(ctrl/f"plan-{i}.npz") as other:
            evidence["0_vs_"+str(i)]={k:stats(first[k],other[k]) for k in first}
    result["fixed_input"]=evidence
    (J/"results.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":main()
