"""Post-run red release and stability evidence. Never imported by a rollout."""
from pathlib import Path
from collections import Counter
import json
import numpy as np

from score_loop import HERE,ROOT,paired,read,compare,stream


def longest_red(folder,layout,first,last):
    half=np.array(layout["configuration"]["cube_half_size_m"])
    table=layout["configuration"]["table_surface_z_m"]
    best=streak=0
    prev=None
    for frame in stream(folder,first,last):
        step=frame["step"]
        poses=np.asarray(frame["poses"])
        radius=np.abs(poses[:,2,:3])@half
        z=poses[:,2,3]
        gap=(z[1]-radius[1]-z[0]-radius[0])*1000
        blue_gap=(z[0]-radius[0]-table)*1000
        xy=1000*np.linalg.norm(poses[1,:2,3]-poses[0,:2,3])
        velocities=np.asarray(frame["velocities"])[:2]
        ok=(frame["states"]==["FREE","FREE","HELD"] and abs(gap)<=1 and abs(blue_gap)<=1 and xy<25
            and (np.linalg.norm(velocities[:,:3],axis=1)<.005).all()
            and (np.linalg.norm(velocities[:,3:],axis=1)<.1).all())
        streak=(streak+1 if prev==step-1 else 1) if ok else 0
        best=max(streak,best)
        prev=step
    return best


def main():
    results=read(HERE/"closed-loop.json")
    prefix=paired.rows(ROOT/paired.PROTOCOL["prefix"]/"retest")
    out={}
    for seed,res in results.items():
        run=HERE/("combined-"+seed)
        folder=run/"retest"
        ref=ROOT/"panda-public-R33A-TF"/run.name
        terminal=res["terminal"]
        records=paired.rows(folder)
        layout=read(folder/"decisions/session.json")["layout"]
        summary=res["summary"]
        first=None
        red=[]
        for r in summary["decisions"]:
            if r["kind"] in (6,7) and r["members"][1]:
                red.append({k:r[k] for k in ("event","kind","accepted","members","support","reason","gaps_mm","errors_xy_mm","action_scores","member_scores","support_scores")})
                if r["kind"]==6 and r["accepted"] and first is None:
                    first=r["step"]
        stable=longest_red(folder,layout,first,records[-1]["end_step"]) if first is not None else 0
        out[seed]=dict(requests=len(records),predictions=summary["predictions"],last_event=summary["last_event"],
                       prefix_R33A=compare(ref,run,prefix),first_rejection=summary["first_rejection"],
                       terminal=summary["terminal"],physical_success=terminal["physical_task_success"],
                       all_home=terminal["all_arms_home"],blue_stable_steps=res["blue_stable_steps"],
                       red_stable_steps=stable,red_operations=red,safety_abort=terminal["safety_abort"],
                       last_autonomous=summary["decisions"][-1:] or [],
                       rejected=[(r["event"],r["reason"]) for r in summary["decisions"] if not r["accepted"]])
    (HERE/"physical.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
