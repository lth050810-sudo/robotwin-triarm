"""Observe native-1 event 43 without modifying the archived requests or any solver setting."""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

J=Path(__file__).resolve().parent
sys.path.insert(0,str(J.parent/"panda-depth-pilot-R30"))
import pilot
from envs.robot.triarm_contact_contract import SupportLease

pilot.J=J
out=J/("native-1-"+sys.argv[2])
step=pilot.RecordedPhysics.step

def observed(self,session,payload):
    if session.index!=43:
        return step(self,session,payload)
    task=session.task
    start=task._sim_step
    plans={}
    meta=dict(start=start,seed=task.layout_metadata["layout_seed"],torch_seed=torch.initial_seed(),
              torch_threads=torch.get_num_threads(),gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
              environment={k:os.getenv(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","PYTHONHASHSEED","CUBLAS_WORKSPACE_CONFIG")},
              actual_planners={})
    for side in ("left","right","third"):
        fn=side+"_plan_path"
        planner=getattr(task.robot,side+"_planner",None)
        meta["actual_planners"][side]=str(type(planner))
        original=getattr(task.robot,fn)
        def record(goal,*args,side=side,original=original,**kwargs):
            result=original(goal,*args,**kwargs)
            plans[side+"_input"]=np.array(goal)
            if result["status"]=="Success":
                for field in ("position","velocity"):
                    plans[side+"_"+field]=np.asarray(result[field]).copy()
            return result
        setattr(task.robot,fn,record)
    observations=[]
    observe=SupportLease.observe
    def support(profile,**kw):
        vals=dict(step=task._sim_step,kind=profile.kind,limit=profile.speed_limit,
                  speed=kw["vertical_speed"],contact=kw["contact"],gap=kw["bottom"]-profile.height)
        try:
            return observe(profile,**kw)
        except Exception as exc:
            vals["error"]=str(exc)
            raise
        finally:
            observations.append(vals)
    SupportLease.observe=support
    try:
        return step(self,session,payload)
    finally:
        SupportLease.observe=observe
        np.savez_compressed(out/"plans.npz",**plans)
        pilot.save(out/"inputs.json",meta)
        pilot.save(out/"support.json",observations)
        # Include the complete previous physical step at the zero-step refusal boundary.
        frames=[f for f in task.factory_trace if start-1<=f["step"]<=task._sim_step]
        with gzip.open(out/"event43.json.gz","wt") as stream:
            json.dump(frames,stream,default=lambda a:a.tolist())

if __name__=="__main__":
    pilot.RecordedPhysics.step=observed
    pilot.main()
