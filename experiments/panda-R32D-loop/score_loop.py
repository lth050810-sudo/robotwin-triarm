"""Read simulator poses only after rollout termination; rescore all decisions independently."""
import json,sys
from pathlib import Path
import numpy as np
J=Path(__file__).resolve().parent
B=J.parent
R31=B/"panda-continue-R31"
sys.path.insert(0,str(B/"panda-rgbd-R30D"))
from score import paired,compare,log,read,cut,stream
from adapter import Deployed
sys.path.insert(0,str(R31))
from readout import apply
model=Deployed()
params=read(R31/"readout.json")
results={}
prefix=paired.rows(B/paired.PROTOCOL["prefix"]/"retest")
for seed in range(2026112201,2026112205):
    ref=R31/f"R31-{seed}"
    p=J/f"D-{seed}"
    d=p/"retest"
    result=read(d/"result.json")
    summary=paired.score(p)
    rec=paired.rows(d)
    heads=log(p/"heads.jsonl")
    layout=read(d/"decisions/session.json")["layout"]
    counter={}
    for e in ([37] if seed==2026112201 else [64] if seed==2026112202 else []):
        h=log(ref/"heads.jsonl")[e]
        pred={"kind":h["selected_kind"]}
        model.update(ref,e,pred,h)
        counter[e]=dict(kind=pred["kind"],member=pred["members"].tolist(),support=pred["support"].tolist(),m=h["d_member"],s=h["d_support"])
    events=summary["decisions"]
    steps={r["step"] for r in events}
    geo={}
    if steps:
        half=np.array(layout["configuration"]["cube_half_size_m"])
        for f in stream(d,min(steps),max(steps)):
            if f["step"] not in steps:continue
            poses=np.array(f["poses"])
            z=poses[:,2,3]
            radius=np.abs(poses[:,2,:3])@half
            gaps=z-radius-np.r_[layout["configuration"]["table_surface_z_m"],(z+radius)[:2]]
            geo[f["step"]]=dict(gaps_mm=(1000*gaps).tolist(),horizontal_mm=(1000*np.linalg.norm(poses[:,:2,3]-np.vstack([layout["stack_xy"],poses[:2,:2,3]]),axis=1)).tolist())
    residual={r["event"]:r for r in log(p/"residual.jsonl")}
    for ev in events:
        e=ev["event"];h=heads[e]
        feature=np.load(p/"grids"/f"{e}.feedback.npy")
        action=apply(np.array(residual[e]["scores"],np.float32),feature,np.array(params["weights"]),params["bias"])
        assert np.array_equal(action,h["selection_logits"])
        pred=dict(kind=ev["kind"]);model.update(p,e,pred,h.copy())
        assert pred["members"].tolist()==ev["members"] and pred["support"].tolist()==ev["support"]
        ev.update(**geo[ev["step"]],action=action.tolist(),member=h["d_member"],support_scores=h["d_support"])
        if e in counter:
            old=log(ref/"heads.jsonl")[e]
            counter[e]["same_history"]=old["history"]==h["history"]
            counter[e]["same_xyz"]=all(np.array_equal(np.load(ref/"grids"/f"{t}.npy"),np.load(p/"grids"/f"{t}.npy")) for t in range(e-2,e+1))
            counter[e]["same_action_scores"]=old["selection_logits"]==h["selection_logits"]
            counter[e]["same_upstream_members"]=old["member_logits"]==h["member_logits"]
    first=summary.get("first_accepted")
    stable=(paired.blue(d,rec[first]["observation_step"],rec[-1]["end_step"],teacher=True)["stable_steps"] if first is not None else 0)
    results[seed]=dict(prefix=compare(ref,p,prefix),archived_input=counter,blue_stable_steps=stable,stack=result["terminal"]["physical_task_success"],home=result["terminal"]["all_arms_home"],summary=summary)
(J/"results.json").write_text(json.dumps(results,indent=2)+"\n")
