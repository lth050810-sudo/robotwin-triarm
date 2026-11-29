"""Sensor-only correction teacher; physical evidence is inspected separately in verify()."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

J = Path(__file__).resolve().parent
sys.path.insert(0, str(J.parent/"panda-red-R33B-survey"))
import geometry_audit as camera


def geometry(obs, depth_file):
    with np.load(depth_file) as data:
        views = camera.visible_surfaces(obs["images"], data, np.array(obs["goal_xy_m"]))
        red = camera.cube_fit(views["red"])
        blue = camera.cube_fit(views["blue"], on_table=True)
    xy = np.array(red["center"][:2])-blue["center"][:2]
    return dict(offset=xy.tolist(),xy_mm=float(np.linalg.norm(xy)),
                gap_mm=float(red["low"][2]-blue["high"][2]),
                red_faces=red["faces"],blue_faces=blue["faces"])


def grip_payload(obs, template):
    action = np.asarray(template["action"]).reshape(3,8).copy()
    action[:,7] = [obs["contact"]["gripper_targets"][f"arm_{i}"] for i in range(3)]
    return dict(template,action=action.ravel().tolist())


def adjust(obs, template, delta):
    action = np.asarray(grip_payload(obs,template)["action"]).reshape(3,8)
    action[:,:7] = obs["ee"]
    action[1,:3] += np.array(delta)/1000
    return dict(template,action_type="ee",action=action.ravel().tolist())


def settle(obs, template):
    return dict(template,action_type="qpos",action=np.asarray(obs["control_target"]).ravel().tolist())


def repair_blue(session,guard,release,template):
    """Replay-generated prehistory only. Rebind legal blue approach to public wrist feedback."""
    for _ in range(4):
        obs=session.observe()
        a=obs["contact"]["release_adjustment"]
        if not a or a["arm"]!="arm_0":
            raise ValueError("Blue release has no public adjustment")
        poses=np.asarray(obs["ee"]).copy()
        previous=a["target_pose"][2]
        measured=poses[0,2]
        poses[0]=a["reference_pose"]
        poses[0,2]=min(previous,max(previous-.00045,measured-.00042))
        act=np.asarray(grip_payload(obs,template)["action"]).reshape(3,8)
        act[:,:7]=poses
        guard.step(session,dict(template,action_type="ee",action=act.ravel().tolist()))
        if not session.rows[-1]["positive_label"]:
            raise ValueError("Native blue wrist correction rejected")
        for _ in range(2):
            obs=session.observe()
            guard.step(session,settle(obs,template))
            if not session.rows[-1]["positive_label"]:
                raise ValueError("Native blue settling request rejected")
        session.observe()
        guard.step(session,release)
        fb=session.rows[-1]["feedback"] or {}
        if session.rows[-1]["positive_label"]:
            return
        if fb.get("safety_abort"):
            raise ValueError("Blue prefix guard stopped")
    raise ValueError("Blue prefix did not regain legal release")


def correct(session, guard, task, out, verdict, row, branch, end, begin, capture):
    # The controller reads only public observations, synchronized depth, and admitted
    # public movement packets. task is passed exclusively to the rendering adapter.
    for name in ("collect_run.py", "collect_teacher.py"):
        src=J/name
        if name=="collect_run.py" and "repair_blue" not in sys.modules["__main__"].run.__code__.co_names:
            variant="once" if verdict["seed"] in (2026111710,2026111712,2026111714) else "initial"
            src=J/"collect_versions"/f"collect_run_{variant}.py"
        code=src.read_bytes()
        verdict.setdefault("collector_sha256",{})[name]=hashlib.sha256(code).hexdigest()
        (out/name).write_bytes(code)
    template = row(end-1)["payload"]
    def observe():
        i = session.index
        o = session.observe()
        capture(task,o,out,i)
        return o
    def measure():
        i=session.index
        g=geometry(obs,out/f"frame-{i}.npz")
        print(i, "visible", g["xy_mm"],g["gap_mm"],g["offset"],flush=True)
        verdict.setdefault("sensor_geometry",{})[str(i)]=g
        return g
    def execute(payload, phase=None, designated=False):
        i=session.index
        guard.step(session,payload)
        rec=session.rows[-1]
        fb=rec["feedback"] or {}
        if not rec["positive_label"] or fb.get("executed_steps",0)<=0:
            raise ValueError(f"Teacher request failed e{i} {phase} {fb.get('reason')}")
        if phase:
            verdict["events"].append(dict(event=i,phase=phase,designated=designated))
            verdict["goals"][str(i)]=phase
        return observe()
    obs=observe()
    g=measure()
    # First approach the target horizontal offset while elevated, then lower.
    # Corrections use public fitted surfaces on each successive view.
    dest=np.array([55.,0.]) if verdict["category"]=="xy" else np.zeros(2)
    height=1. if verdict["category"]=="xy" else 37.
    for _ in range(15):
        offset=np.array(g["offset"])
        if verdict["category"]=="xy":
            arrived=40<=g["xy_mm"]<=70 and abs(g["gap_mm"])<=2
        else:
            arrived=g["xy_mm"]<=10 and 25<=g["gap_mm"]<=50
        if arrived:
            break
        delta_xy=np.clip(dest-offset,-30.,30.)
        delta_z=0. if np.linalg.norm(dest-offset)>12 else np.clip(height-g["gap_mm"],-25.,25.)
        obs=execute(adjust(obs,template,[*delta_xy,delta_z]))
        g=measure()
    else:
        raise ValueError("Sensor target was not reached")
    checkpoint=session.index
    verdict.update(checkpoint=checkpoint,designated_event=checkpoint)
    if verdict["category"]=="xy":
        # Gain limited clearance while starting to recenter, then use the admitted
        # public pre-setdown and setdown positions. No pose reset or state injection.
        dx=-np.array(g["offset"])*.2
        obs=execute(adjust(obs,template,[*dx,12.]),"move",True)
    for k in [end-2,end-1]:
        obs=execute(grip_payload(obs,row(k)["payload"]),"move",session.index==checkpoint)
    g=measure()
    # Public RGB-D estimates are noisy below one millimetre. A measured settling
    # action preserves the applied drive targets; commanded descents are bounded.
    for _ in range(8):
        if g["gap_mm"] <= .24:
            break
        if g["xy_mm"]>6 or abs(g["gap_mm"])>5:
            raise ValueError(f"Nominal placement did not return near support: {g}")
        dz=-np.clip(g["gap_mm"]-.11,.15,.48)
        obs=execute(adjust(obs,template,[0,0,dz]),"move")
        obs=execute(settle(obs,template),"move")
        g=measure()
    if g["gap_mm"]>.32 or g["xy_mm"]>6:
        raise ValueError(f"Unresolved sensor placement: {g}")
    verdict["first_release"]=session.index
    for j,phase in enumerate(["begin","p100","p200"]):
        p=row(begin+j)["payload"]
        assert p["requests"]==[dict(arm="arm_1",object="block_1",support="block_0",
                                    op="begin_release" if j==0 else "continue_release")]
        expected=None if j==0 else dict(kind="release",arms=["arm_1"],budget=300,cursor=100*j)
        assert obs["contact"]["pending"]==expected
        obs=execute(p,phase)
    assert list(obs["contact"]["states"].values())==["FREE","FREE","HELD"]
    assert obs["contact"]["pending"] is None
    # Original verified public withdrawal supplies >=100 real simulator steps.
    guard.step(session,grip_payload(obs,row(begin+3)["payload"]))
    last=session.rows[-1]
    if not last["positive_label"] or last["feedback"]["executed_steps"]<100:
        raise ValueError("Red-arm withdrawal failed")


def pair_metrics(frame,table_z,half):
    poses=np.array(frame["poses"])
    centers=poses[:,:3,3]
    radius=np.abs(poses[:,2,:3])@half
    bottom=centers[:,2]-radius
    top=centers[:,2]+radius
    return dict(step=frame["step"],states=frame["states"],
                gap_mm=float((bottom[1]-top[0])*1000),
                xy_mm=float(np.linalg.norm(centers[1,:2]-centers[0,:2])*1000),
                blue_gap_mm=float((bottom[0]-table_z)*1000),
                velocities=frame["velocities"][:2])


def verify(task,session,verdict,out):
    """Post-execution only; none of these data are passed back to the teacher."""
    cfg=task.layout_metadata["configuration"]
    table=cfg["table_surface_z_m"]
    half=cfg["cube_half_size_m"]
    frames=task.factory_trace
    by_step={r["step"]:r for r in frames}
    def at(i):
        return pair_metrics(by_step[session.rows[i]["observation_step"]],table,half)
    checkpoint=at(verdict["checkpoint"])
    release=at(verdict["first_release"])
    verdict.update(checkpoint_physics=checkpoint,release_physics=release)
    is_xy=verdict["category"]=="xy"
    assert ((40<=checkpoint["xy_mm"]<=70 and abs(checkpoint["gap_mm"])<=2) if is_xy
            else (checkpoint["xy_mm"]<=10 and 25<=checkpoint["gap_mm"]<=50))
    assert checkpoint["states"]==release["states"]==["FREE","HELD","HELD"]
    last=0
    best=streak=0
    evidence=[]
    for f in frames:
        if f["step"]<release["step"]:
            continue
        d=pair_metrics(f,table,half)
        v=np.asarray(d["velocities"])
        stable=(d["states"]==["FREE","FREE","HELD"] and abs(d["gap_mm"])<=1
            and abs(d["blue_gap_mm"])<=1 and d["xy_mm"]<25
            and (np.linalg.norm(v[:,:3],axis=1)<.005).all()
            and (np.linalg.norm(v[:,3:],axis=1)<.1).all())
        d["stable"]=bool(stable)
        streak=(streak+1 if last==d["step"]-1 else 1) if stable else 0
        best=max(best,streak)
        last=d["step"]
        evidence.append(d)
    with gzip.open(out/"stable-evidence.json.gz","wt") as stream:
        json.dump(evidence,stream,separators=(",",":"))
    verdict["red_on_blue_stable_steps"]=int(best)
    assert best>=100
    # Check every motion recorded after takeover through completion.
    assert all(r["positive_label"] for r in session.rows[verdict["branch"]:])
    assert [e["phase"] for e in verdict["events"]][-3:]==["begin","p100","p200"]



