"""Replay public requests from reset. Keep only physically admitted, synchronous windows."""
import os
import fcntl
import sys
import traceback
from pathlib import Path
import numpy as np
from inventory import B,J,read,save

sys.path.insert(0,str(B/"panda-rgbd-R30BC"))
import collect as blue_collect
pilot=blue_collect.pilot

def bind_measured_targets(payload,src,i,obs):
    """Rebind an archived teacher's relative wrist correction to public feedback."""
    adjustment=obs["contact"].get("release_adjustment")
    if payload["kind"]!="move" or not adjustment:
        return payload,None
    old=read(src/f"decision-{i:06}-request.json")["observation"]["contact"]["release_adjustment"]
    if not old or old["arm"]!=adjustment["arm"]:
        return payload,None
    act=np.asarray(payload["action"]).reshape(3,8).copy()
    with np.load(src/f"decision-{i:06}.npz") as archive:
        if payload["action_type"]=="ee":
            index=int(old["arm"][-1])
            delta=act[:,:7]-archive["ee"]
            reference_axes=[0,1,3,4,5,6]
            old_reference=np.asarray(old["reference_pose"])
            if not (np.allclose(np.delete(delta,index,axis=0),0,atol=1e-9,rtol=0)
                    and np.allclose(act[index,reference_axes],old_reference[reference_axes],atol=1e-9,rtol=0)):
                return payload,None
            act[:,:7]=np.asarray(obs["ee"])
            act[index,reference_axes]=np.asarray(adjustment["reference_pose"])[reference_axes]
            measured_target=act[index,2]+delta[index,2]
            old_increment=old["target_pose"][2]-(archive["ee"][index,2]+delta[index,2])
            previous=adjustment["target_pose"][2]
            # A zero increment in the teacher packet means retain the last Z target.
            # For a descent retain both archived limits (increment and tracking).
            act[index,2]=min(previous,max(previous-old_increment,measured_target))
        else:
            previous=archive["control_target"].reshape(3,8)
            if not np.allclose(act[:,:7],previous[:,:7],atol=1e-9,rtol=0):
                return payload,None
            act[:,:7]=np.asarray(obs["control_target"]).reshape(3,8)[:,:7]
    new=dict(payload,action=act.ravel().tolist())
    return new,float(np.max(np.abs(np.asarray(payload["action"])-act.ravel())))

def replay(case,out,result):
    folder=B/case["folder"]
    src=folder/"decisions"
    goals={int(i):v for i,v in case["goals"].items()}
    need={t for e in goals for t in range(e-2,e+1)}
    config=read(folder/"binding.json")["configuration"]
    config["save_path"]=str(out/"unused")
    task=pilot.stack_blocks_triarm()
    try:
        task.setup_demo(**config)
        session_info=read(src/"session.json")
        assert task.layout_metadata==session_info["layout"]
        session=pilot.DecisionSession(task,out/"decisions",instruction=session_info["instruction"],
                                      label_source="interface_probe",provenance={"source":case["name"]})
        guard=pilot.RecordedPhysics(task)
        streak=best=0
        last=None
        count=len(list(src.glob("decision-??????.json")))
        for i in range(count):
            result["event"]=i
            obs=session.observe()
            if i in need:
                step=task._sim_step
                pilot.snapshot(task,obs,out/f"frame-{i}.npz")
                pilot.empty_table(task,out/f"empty-{i}.npz")
                assert step==task._sim_step==obs["sim_step"]
            row=read(src/f"decision-{i:06}.json")
            p=row["payload"]
            if case["name"].startswith("full") and result["attempt"]>=2:
                p,change=bind_measured_targets(p,src,i,obs)
                if change is not None:
                    result.setdefault("measurement_bindings",[]).append([i,p["action_type"],change])
            n=len(task.factory_trace)
            guard.step(session,p)
            now=session.rows[-1]
            fb=now["feedback"]
            if not fb or fb["safety_abort"]:
                raise ValueError(f"safety stop or missing receipt at {i}: {fb}")
            if now["returned_accepted"]!=row["returned_accepted"]:
                raise ValueError(f"replay acceptance differs at {i}: {fb.get('reason')}")
            if i in goals:
                arm,phase=goals[i]
                pending=obs["contact"]["pending"]
                assert now["returned_accepted"] and fb["executed_steps"]>0
                if phase in ("p100","p200"):
                    assert pending==dict(kind="release",arms=[f"arm_{arm}"],budget=300,cursor=int(phase[1:]))
                else:
                    assert pending is None
            for f in task.factory_trace[n:]:
                if f["states"]!=["FREE","HELD","HELD"]:
                    streak=0
                    continue
                g=blue_collect.geometry(f,task.layout_metadata)
                v=np.asarray(f["velocities"][0])
                ok=abs(g["gap_mm"])<1 and g["xy_mm"]<25 and np.linalg.norm(v[:3])<.005 and np.linalg.norm(v[3:])<.1
                streak=(streak+1 if last==f["step"]-1 else 1) if ok else 0
                last=f["step"]
                best=max(best,streak)
        result.update(blue_stable_steps=best,terminal=fb["policy_contact"]["completion"])
        assert best>=100
        if case["name"].startswith("full"):
            assert result["terminal"]["all_arms_home"] and result["terminal"]["physical_task_success"]
        result["passed"]=True
    finally:
        task.close_env(clear_cache=True)

if __name__=="__main__":
    idx,a=map(int,sys.argv[1:])
    case=read(J/"inventory.json")[idx]
    lock=(J/(case["name"]+".lock")).open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    if any(read(p)["passed"] for p in J.glob(case["name"]+"-a*/verdict.json")):
        sys.exit(0)
    out=J/f"{case['name']}-a{a}"
    if out.exists():
        sys.exit(0)
    out.mkdir()
    result=dict(passed=False,source=case["name"],attempt=a)
    try:
        replay(case,out,result)
    except Exception:
        result["error"]=traceback.format_exc()
    finally:
        save(out/"verdict.json",result)
