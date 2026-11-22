"""Verify the one-change experiment, including the executed history and physical state."""
import json
import sys
from pathlib import Path
import numpy as np

J=Path(__file__).resolve().parent
B=J.parent
R=B/"panda-onpolicy-R13"
sys.path[:0]=[str(R),str(B/"panda-hold-window-20261121-R5"),
              str(B/"panda-history-20261120-R2/candidate/src")]
from protocol import read,sha
from evidence import rows,stream
from window_eval import public_key,state_key
from policy.robofactory_dp_panda.request_history import History,fields

control=R/"R13-2026112202"
old,new=control/"retest",J/"probe-v2"
a,b=rows(old),rows(new)
assert len(b)==39
res=read(new/"result.json")
assert res["validation"]["passed"] and res["source_unchanged"] and res["timing"]["passed"]
if res["error"] is not None:
    assert b[-1]["feedback"]["safety_abort"] and res["error"].strip().endswith("ValueError: Safety stop")
assert read(old/"decisions/session.json")["layout"]==read(new/"decisions/session.json")["layout"]
hist=History()
for i in range(39):
    assert public_key(old,i)==public_key(new,i)
    if i==38:break
    for k in ("payload","returned_accepted","observation_step","end_step"):
        assert a[i][k]==b[i][k],(i,k)
    hist.append(*fields(b[i]["payload"]),b[i]["feedback"])
head=json.loads((control/"heads.jsonl").read_text().splitlines()[38])
assert np.array_equal(hist.vector(),head["history"])
step=a[38]["observation_step"];assert step==b[38]["observation_step"]==8871
state=state_key(old,step)
assert state and state==state_key(new,step)
r=b[38];p=r["payload"]
assert p==dict(kind="contact",duration_steps=100,requests=[
    dict(arm="arm_0",object="block_0",support="table",op="begin_release")])
frame=next(stream(new,r["end_step"],r["end_step"]))
scene=read(new/"decisions/session.json")["layout"];cfg=scene["configuration"]
m=np.array(frame["poses"][0]);gap=float(1000*(m[2,3]-abs(m[2,:3])@cfg["cube_half_size_m"]-cfg["table_surface_z_m"]))
f=r["feedback"]
assert f["accepted"]==r["returned_accepted"] and f["executed_steps"]==r["end_step"]-step
out=dict(seed=2026112202,event=38,step=step,history_requests_matched=38,public_observations_matched=39,
         public_sha256=public_key(old,38),physics_sha256=state,history_vector_matches_archive=True,
         control=dict(payload=a[38]["payload"],accepted=a[38]["returned_accepted"],end_step=a[38]["end_step"]),
         branch=dict(payload=p,accepted=r["returned_accepted"],executed_steps=f["executed_steps"],
                     end_step=r["end_step"],reason=f.get("reason"),stage=f.get("stage"),detail=f.get("detail"),
                     pending=f["policy_contact"]["pending"],states=f["policy_contact"]["states"],
                     blue_gap_mm=gap,blue_xy_mm=1000*float(np.linalg.norm(m[:2,3]-scene["stack_xy"])),
                     safety_abort=f["safety_abort"]),timing=res["timing"],source_unchanged=res["source_unchanged"])
for line in (J/"frozen.sha256").read_text().splitlines():
    h,name=line.split(maxsplit=1);assert sha(J/name)==h
(J/"counterfactual.json").write_text(json.dumps(out,indent=2))
