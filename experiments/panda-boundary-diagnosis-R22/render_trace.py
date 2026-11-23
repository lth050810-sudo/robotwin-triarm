"""Re-render archived physical snapshots in an isolated scene, without advancing physics."""
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import sapien

OUT=Path(__file__).resolve().parent
BASE=OUT.parent
SRC=BASE/"panda-history-20261120-R2/candidate/src"
ref=BASE/"panda-direction-R21/R21-2026112201/retest"
os.chdir(SRC)
sys.path[:0]=[str(SRC),str(SRC/"tests")]
from scripts.robot_config import load_task_config
from envs.stack_blocks_triarm import stack_blocks_triarm

def read(p):
    return json.loads(p.read_text())

def main():
    out=OUT/"rendered/decisions"
    out.mkdir(exist_ok=True,parents=True)
    cfg,_=load_task_config("stack_blocks_triarm","stack_blocks_triarm_teacher")
    binding=read(ref/"binding.json")["configuration"]
    cfg.update({k:binding[k] for k in ("stack_layout_v1","seed","now_ep_num","eval_mode","policy_contact_v2","need_plan","save_data","collect_data","render_freq","eval_video_log")})
    cfg["save_path"]=str(out/"unused")
    task=stack_blocks_triarm()
    rows=read(ref/"decisions/session.json")
    changes={}
    task.setup_demo(**cfg)
    try:
        assert task.layout_metadata==rows["layout"]
        steps=[read(ref/f"prediction-{j:06}.json")["observation_step"] for j in range(34,39)]
        with gzip.open(ref/"physical_trace.json.gz","rt") as fh:
            frames={f["step"]:f for f in json.load(fh) if f["step"] in steps}
        for j,step in zip(range(34,39),steps):
            f=frames[step]
            for i,side in enumerate(("left","right","third")):
                arm=f["arm_feedback"][i]
                art=getattr(task.robot,side+"_entity")
                art.set_qpos(np.array(arm["qpos"]))
                art.set_qvel(np.array(arm["qvel"]))
                for joint,value in zip(getattr(task.robot,side+"_arm_joints"),arm["tracking"]["target"]):
                    joint.set_drive_target(value)
                for joint,value in zip(getattr(task.robot,side+"_gripper"),f["jaws"][i]["targets"]):
                    joint[0].set_drive_target(value)
                block=getattr(task,"block_"+str(i)).actor
                block.set_pose(sapien.Pose(np.asarray(f["poses"][i],dtype=np.float32)))
            raw=task.get_obs()
            tag=f"decision-{j:06}"
            origin=ref if j<38 else OUT/"capture"
            p=read(origin/"decisions"/(tag+"-request.json"))["observation"]
            assert p["sim_step"]==step
            arrays={cam:raw["observation"][cam]["rgb"] for cam in ("head_camera","right_camera","left_camera","third_camera")}
            arrays.update(state=raw["joint_state"]["vector"],control_target=raw["control_target"]["vector"],
                          ee=np.array([raw["ee_state"][k+"_endpose"] for k in ("left","right","arm_2")]))
            np.savez_compressed(out/(tag+".npz"),**arrays)
            (out/(tag+"-request.json")).write_text(json.dumps(dict(observation=p, rendered_from_original_trace=True)))
            if j<38:
                with np.load(ref/"decisions"/(tag+".npz")) as original:
                    changes[j]={k:dict(max_abs=float(abs(original[k].astype(float)-arrays[k]).max()),different=int((original[k]!=arrays[k]).sum())) for k in arrays}
        (OUT/"render-check.json").write_text(json.dumps(changes,indent=2))
    finally:
        task.close_env(clear_cache=True)


if __name__=="__main__":
    main()

