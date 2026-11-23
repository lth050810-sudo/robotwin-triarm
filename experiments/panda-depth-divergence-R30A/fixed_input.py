"""Fixed-input, same-device planner control. No simulated request is submitted."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys
import numpy as np
import torch

J=Path(__file__).resolve().parent
sys.path.insert(0,str(J.parent/"panda-depth-pilot-R30"))
import pilot
sys.path.insert(0,str(J.parent/"dp20-red-6iUIzN"))
from audit import stream
from curobo.wrap.reacher.motion_gen import MotionGenConfig

def main():
    d=J.parent/"panda-takeover-R26/native-1/retest"
    frame=next(stream(d,8495,8495))
    event=pilot.read(d/"decisions/decision-000043.json")
    conf=pilot.read(d/"binding.json")["configuration"]
    folder=J/"fixed-input"
    folder.mkdir()
    conf["save_path"]=str(folder/"unused")
    task=pilot.stack_blocks_triarm()
    try:
        task.setup_demo(**conf)
        assert not task.robot.communication_flag
        states=[np.asarray(r["qpos"],dtype=getattr(task.robot,side+"_entity").get_qpos().dtype)
                for side,r in zip(("left","right","third"),frame["arm_feedback"])]
        goals=np.array(event["payload"]["action"]).reshape(3,8)[:,:7].copy()
        goals[:,3:]/=np.linalg.norm(goals[:,3:],axis=1,keepdims=True)
        inputs=np.array(states)
        np.savez(folder/"inputs.npz",qpos=inputs,goals=goals)
        evidence={}
        settings=inspect.signature(MotionGenConfig.load_from_robot_config).parameters
        evidence["installed"]=dict(path=inspect.getfile(MotionGenConfig),
              defaults={k:str(settings[k].default) for k in ("ik_seed","graph_seed") if k in settings})
        for i in range(3):
            output={}
            for j,side in enumerate(("left","right","third")):
                # Reset ordinary public RNGs and the planner sampler identically before each call.
                random.seed(conf["seed"]);np.random.seed(conf["seed"]);torch.manual_seed(conf["seed"])
                planner=getattr(task.robot,side+"_planner")
                planner.motion_gen.reset_seed()
                result=getattr(task.robot,side+"_plan_path")(goals[j].copy(),last_qpos=states[j].copy())
                assert result["status"]=="Success",result["status"]
                for key in ("position","velocity"):output[side+"_"+key]=np.asarray(result[key]).copy()
            np.savez_compressed(folder/f"plan-{i}.npz",**output)
            evidence[str(i)]={k:dict(shape=list(v.shape),sha256=hashlib.sha256(v.tobytes()).hexdigest()) for k,v in output.items()}
        evidence["environment"]={k:os.getenv(k) for k in ("CUDA_VISIBLE_DEVICES","OMP_NUM_THREADS","MKL_NUM_THREADS","PYTHONHASHSEED","CUBLAS_WORKSPACE_CONFIG")}
        evidence["torch_threads"]=torch.get_num_threads()
        pilot.save(folder/"results.json",evidence)
    finally:
        task.close_env(clear_cache=True)

if __name__=="__main__":
    main()
