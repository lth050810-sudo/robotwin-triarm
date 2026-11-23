"""Replay an archived public-action prefix and sample cameras without advancing physics."""
import json
import os
import sys
from pathlib import Path
import numpy as np
import sapien

J = Path(__file__).resolve().parent
B = J.parent
SRC = B/"panda-history-20261120-R2/candidate/src"
sys.path[:0] = [str(SRC), str(SRC/"tests")]
os.chdir(SRC)  # Simulator imports resolve asset manifests relative to the source tree.
from envs.stack_blocks_triarm import stack_blocks_triarm
from scripts.panda_learning import DecisionSession
from panda_teacher_evidence import RecordedPhysics

CAMS = ("head_camera","left_camera","right_camera","third_camera")
def read(p):
    return json.loads(p.read_text())

def save(p,v):
    p.write_text(json.dumps(v,indent=2,default=lambda x:x.tolist())+"\n")

def snapshot(task,obs,path):
    cams = task.cameras
    devices = [cams.static_camera_list[cams.head_camera_id],cams.left_camera,cams.right_camera,cams.third_camera]
    data = {}
    for name,c in zip(CAMS,devices):
        pos = c.get_picture("Position")
        depth = (-1000*pos[:,:,2]).astype("float32")
        mask = (pos[:,:,3]<1) & np.isfinite(depth) & (depth>0)
        color = (c.get_picture("Color")*255).clip(0,255).astype(np.uint8)
        if obs is not None:
            assert np.array_equal(color[:,:,:3],obs["images"][name])
        data[name+"_depth"] = depth
        data[name+"_valid"] = mask
        data[name+"_K"] = c.get_intrinsic_matrix()
        data[name+"_E"] = c.get_extrinsic_matrix()
    np.savez_compressed(path,**data)

def empty_table(task,path):
    saved=[]
    try:
        for entity in task.scene.entities:
            if entity.name == task.table.name:
                continue
            for comp in entity.components:
                if isinstance(comp,sapien.render.RenderBodyComponent):
                    saved.append((comp,comp.visibility))
                    comp.visibility=0
        assert saved
        task._update_render()
        task.cameras.update_picture()
        snapshot(task,None,path)
    finally:
        for comp,value in saved:
            comp.visibility=value
        task._update_render()

def main():
    name,rep=sys.argv[1:3]
    assert name in ("high-0","native-1")
    folder=B/"panda-takeover-R26"/name/"retest"
    d=folder/"decisions"
    out=J/(name+"-"+rep)
    out.mkdir()
    config=read(folder/"binding.json")["configuration"]
    config["save_path"]=str(out/"unused")
    session=read(d/"session.json")
    os.chdir(SRC)
    task=stack_blocks_triarm()
    records=[]
    try:
        task.setup_demo(**config)
        assert task.layout_metadata==session["layout"]
        rec=DecisionSession(task,out/"decisions",instruction=session["instruction"],label_source="interface_probe",provenance={"source":name})
        guard=RecordedPhysics(task)
        for i in range(45):
            stem=f"decision-{i:06}"
            obs=rec.observe()
            original=read(d/(stem+"-request.json"))["observation"]
            actual={k:v for k,v in obs.items() if k not in ("images","state","control_target","ee")}
            actual=json.loads(json.dumps(actual,default=lambda x:x.tolist()))
            with np.load(d/(stem+".npz")) as old:
                diffs={k:float(np.max(np.abs(old[k].astype(float)-np.asarray(obs["images"][k] if k in CAMS else obs[k])))) for k in old.files}
            row=read(d/(stem+".json"))
            record=dict(event=i,step=obs["sim_step"],max_diff=diffs,public_equal=actual==original,
                        goal=obs["goal_xy_m"],public_diff=[k for k in original if original[k]!=actual.get(k)])
            if i>=41:
                step=task._sim_step
                snapshot(task,obs,out/f"frame-{i}.npz")
                empty_table(task,out/f"empty-{i}.npz")
                assert step==task._sim_step
            guard.step(rec,row["payload"])
            new=rec.rows[-1]
            record["receipt_diff"]=[k for k in ("accepted","executed_steps","reason","policy_contact","safety_abort","sim_step","sim_time") if new["feedback"].get(k)!=row["feedback"].get(k)]
            record["request_equal"]=new["request"]==row["request"]
            record["steps"]=new["feedback"]["executed_steps"]
            record["accepted"]=new["returned_accepted"]
            record["end_equal"]=new["end_step"]==row["end_step"] and new["end_time"]==row["end_time"]
            records.append(record)
            save(out/"alignment.json",records)
    finally:
        task.close_env(clear_cache=True)

if __name__=="__main__":
    main()
