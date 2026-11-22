"""Follow the fresh R8 trajectory and test the first post-handoff geometrically ready held state."""
from pathlib import Path
import json,time,sys,os
import numpy as np
from prefix_plan import install
J=Path(__file__).resolve().parent;B=J.parent;A=(B/'panda-history-20261120-R2/candidate/src').resolve()
source=A/'scripts/run_panda_dp.py';os.chdir(A)
ref=J/'16-R8';d=ref/'retest/decisions'
read=lambda p:json.loads(p.read_text())
current=0
tested=False
def choose(i,obs,task):
    global current,tested
    current=i+1
    p=d/f'decision-{i:06}.json'
    for _ in range(1800):
        if p.exists() or (ref/'retest/result.json').exists():break
        time.sleep(.25)
    tag=f'decision-{i:06}';q=d/(tag+'-request.json')
    if not q.exists() and (ref/'retest/result.json').exists():return None
    old=read(q)['observation']
    assert all(json.dumps(obs[k],sort_keys=True,default=lambda x:x.tolist())==json.dumps(old[k],sort_keys=True) for k in old)
    with np.load(d/(tag+'.npz')) as arr:
        for k in arr.files:assert np.array_equal(arr[k],obs[k] if k in obs else obs['images'][k]),(i,k)
    if i>=40:
        frame=task.factory_trace[-1];m=np.array(frame['poses'][0]);assert frame['step']==obs['sim_step']
        cfg=read(d/'session.json')['layout']
        gap=1000*(m[2,3]-abs(m[2,:3])@cfg['configuration']['cube_half_size_m']-cfg['configuration']['table_surface_z_m'])
        xy=1000*np.linalg.norm(m[:2,3]-cfg['stack_xy'])
        if frame['states'][0]=='HELD' and -1<=gap<=.3 and xy<=25 and obs['contact']['pending'] is None:
            (J/'probe-event.json').write_text(json.dumps(dict(event=i,step=obs['sim_step'],xy_mm=xy,gap_mm=gap)))
            tested=True
            return dict(kind='contact',duration_steps=100,requests=[dict(arm='arm_0',object='block_0',support='table',op='begin_release')])
    return read(p)['payload'] if p.exists() else None
sys.path[:0]=[str(A),str(A/'tests')]
install(J,None,ref,1000,'probe',lambda:current)
s=source.read_text()
a=s.index("    if args.mode=='replay':");b=s.index("    settle = None",a)
s=s[:a]+"    assert Path(args.reference)==d\n"+s[b:]
a=s.index('                if index>=len(reference)');b=s.index('            elapsed=',a)
s=s[:a]+"                payload=choose(index,obs,task)\n                if payload is None:break\n"+s[b:]
s=s.replace("if status=='success':break","if status=='success' or finished():break")
sys.argv=[str(source),'--mode','replay','--reference',str(d),'--seed','2026111716','--output',str(J/'probe-16')]
exec(compile(s,str(source),'exec'),dict(__file__=str(source),__name__='__main__',choose=choose,finished=lambda:tested,d=d))
