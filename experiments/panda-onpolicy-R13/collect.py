"""Reproduce a model failure boundary and give only subsequent decisions to the teacher."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

J = Path(__file__).resolve().parent
B = J.parent
A = B / "panda-history-20261120-R2/candidate/src"
R = B / "panda-handoff-R11"
layout, cut, run = sys.argv[1], int(sys.argv[2]), sys.argv[3]
assert (layout, cut) in {("0", 36), ("16", 43), ("16", 44)}
seed = 0 if layout == "0" else 2026111716
ref = R / f"{layout}-R10"
d = ref / "retest/decisions"
out = J / run
sys.path[:0] = list(map(str, [A, A / "tests", R, B / "panda-penetration-R12"]))
from geometry import hand_fk
from panda_scripted_teacher import ScriptedTeacher
from prefix_plan import install

def read(p):
    return json.loads(p.read_text())

fk = hand_fk(read(ref / "retest/binding.json")["configuration"])
scene = read(d / "session.json")["layout"]
source = A / "scripts/run_panda_dp.py"
current = -1
teacher = None
done = False

def actions(obs):
    arr = np.array(obs["control_target"], dtype=float).reshape(3, 8).copy()
    for i in range(3):
        arr[i, 7] = obs["contact"]["gripper_targets"][f"arm_{i}"]
    return arr

def move(obs, arr):
    holding = [dict(arm=f"arm_{i}", object=f"block_{i}") for i in range(3)
               if obs["contact"]["states"][f"arm_{i}"] == "HELD"]
    if holding and holding[0]["arm"] == "arm_0":
        holding[0]["support"] = "table"
    return dict(kind="move", action_type="qpos", action=arr.ravel().tolist(), holding=holding)

def choose(i, obs, task):
    global current, teacher, done
    current = i
    if i <= cut:
        tag = f"decision-{i:06}"
        old = read(d / (tag + "-request.json"))["observation"]
        for k, v in old.items():
            assert json.dumps(obs[k],sort_keys=True,default=lambda x:x.tolist()) == json.dumps(v,sort_keys=True), (i,k)
        with np.load(d / (tag + ".npz")) as a:
            for k in a.files:
                assert np.array_equal(a[k],obs[k] if k in obs else obs["images"][k]), (i,k)
        if i < cut:
            return read(d / (tag + ".json"))["payload"]
    frame = task.factory_trace[-1]
    assert frame["step"] == obs["sim_step"]
    m = np.asarray(frame["poses"][0])
    gap = m[2,3] - abs(m[2,:3]) @ scene["configuration"]["cube_half_size_m"] - scene["configuration"]["table_surface_z_m"]
    offset = np.asarray(scene["stack_xy"]) - m[:2,3]
    arr = actions(obs)
    if frame["states"][0] == "FREE" and obs["contact"]["pending"] is None:
        # Gather enough post-release physical evidence with public requests.
        if all(f["states"][0] == "FREE" for f in task.factory_trace[-110:]):
            done = True
        return move(obs, arr)
    if teacher is None and gap <= .0028 and np.linalg.norm(offset) <= .008:
        req = dict(arm="arm_0", object="block_0", support="table")
        teacher = ScriptedTeacher([dict(kind="contact", duration_steps=100,
            requests=[dict(req, op=op)],label=f"release_0_{j}") for j,op in
            enumerate(("begin_release","continue_release","continue_release"))])
    if teacher is not None:
        return teacher.choose(obs)
    assert frame["states"] == ["HELD"] * 3 and i-cut < 40
    q = np.asarray(frame["arm_feedback"][0]["tracking"]["measured"])
    start = fk(q)
    # Translate the held cube gradually, retaining the measured wrist orientation.
    xy = offset * min(1., .010 / max(1e-9,np.linalg.norm(offset)))
    dz = -min(.012, max(0., gap-.0012))
    target = start[:3,3] + np.r_[xy,dz]
    def residual(x):
        t = fk(x)
        rotation = Rotation.from_matrix(start[:3,:3].T @ t[:3,:3]).as_rotvec()
        return np.r_[t[:3,3]-target, .25*rotation, .002*(x-q)]
    fit = least_squares(residual,q,bounds=(q-.15,q+.15),gtol=1e-10)
    assert fit.success and np.linalg.norm(residual(fit.x)[:3]) < .001
    arr[0,:7] = fit.x
    return move(obs,arr)

os.chdir(A)
if layout == "16":
    install(R,None,ref,40,"probe",lambda:current+1)
s = source.read_text()
a=s.index("    if args.mode=='replay':"); b=s.index("    settle = None",a)
s=s[:a]+"    assert Path(args.reference)==d\n"+s[b:]
a=s.index("                if index>=len(reference)"); b=s.index("            elapsed=",a)
s=s[:a]+"                payload=choose(index,obs,task)\n"+s[b:]
s=s.replace("if status=='success':break","if status=='success' or finished():break")
sys.argv=[str(source),"--mode","replay","--reference",str(d),"--seed",str(seed),"--output",str(out)]
exec(compile(s,str(source),"exec"),dict(__file__=str(source),__name__="__main__",choose=choose,d=d,finished=lambda:done))
