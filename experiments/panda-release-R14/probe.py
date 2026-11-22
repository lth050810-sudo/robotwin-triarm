"""Apply exactly one counterfactual public request at the recorded R13 boundary."""
import json
import os
import sys
from pathlib import Path

import numpy as np

J=Path(__file__).resolve().parent
B=J.parent
R=B/"panda-onpolicy-R13"
SRC=B/"panda-history-20261120-R2/candidate/src"
ref=R/"R13-2026112202/retest/decisions"
out=J/"probe-v2"
runner=SRC/"scripts/run_panda_dp.py"
read=lambda p:json.loads(p.read_text())
target=38
last=-1
sys.path[:0]=[str(SRC),str(SRC/"tests"),str(R)]
from protocol import sha
layout=dict(mode="development_manifest",max_offset_m=.01,manifest=str(R/"layouts.json"),
            manifest_sha256=read(R/"protocol.json")["layout_sha256"])
assert sha(R/"layouts.json")==layout["manifest_sha256"]

def choose(i,obs):
    global last
    assert i==last+1 and i<=target
    tag=f"decision-{i:06}"
    expected=read(ref/(tag+"-request.json"))["observation"]
    for k,v in expected.items():
        assert json.dumps(obs[k],sort_keys=True,default=lambda x:x.tolist())==json.dumps(v,sort_keys=True),(i,k)
    with np.load(ref/(tag+".npz")) as a:
        for k in a.files:
            assert np.array_equal(a[k],obs[k] if k in obs else obs["images"][k]),(i,k)
    if i:
        name=f"decision-{i-1:06}.json"
        old,new=read(ref/name),read(out/"decisions"/name)
        for k in ("payload","returned_accepted","observation_step","end_step"):
            assert old[k]==new[k],(i-1,k)
        for k in ("accepted","executed_steps","reason","sim_step"):
            assert old["feedback"].get(k)==new["feedback"].get(k),(i-1,k)
        left=old["feedback"]["policy_contact"].copy()
        right=new["feedback"]["policy_contact"].copy()
        # The independently reset environment assigns a fresh capability UUID.
        for cap in (left,right):assert len(cap.pop("episode_generation"))==32
        assert left==right,(i-1,"contact feedback")
    last=i
    if i<target:return read(ref/(tag+".json"))["payload"]
    return dict(kind="contact",duration_steps=100,requests=[
        dict(arm="arm_0",object="block_0",op="begin_release",support="table")])

os.chdir(SRC)
s=runner.read_text()
start=s.index("    if args.mode=='replay':");end=s.index("    settle = None",start)
s=s[:start]+"    assert Path(args.reference)==ref\n"+s[end:]
start=s.index("                if index>=len(reference)");end=s.index("            elapsed=",start)
s=s[:start]+"                payload=choose(index,obs)\n"+s[end:]
s=s.replace("    config.update(seed=","    config['stack_layout_v1']=layout\n    config.update(seed=")
s=s.replace("if status=='success':break","if status=='success' or index==target:break")
sys.argv=[str(runner),"--mode","replay","--reference",str(ref),"--seed","2026112202","--output",str(out)]
exec(compile(s,str(runner),"exec"),dict(__file__=str(runner),__name__="__main__",choose=choose,ref=ref,layout=layout,target=target))
