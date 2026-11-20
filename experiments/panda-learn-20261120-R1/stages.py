"""Post-hoc diagnostics, separate from simulation and policy inputs."""
from pathlib import Path
import sys,json
import numpy as np
J=Path(__file__).resolve().parent;P=J.parent/'dp20-hold-MlmncE'
sys.path.insert(0,str(J.parent/'dp20-red-6iUIzN'));from audit import stream
read=lambda p:json.loads(p.read_text())
def measure(d):
 f=d/'retest';s=read(f/'decisions/session.json')['layout'];r=read(f/'result.json');t=r['terminal'];ds=[read(p) for p in sorted((f/'decisions').glob('decision-*.json')) if '-request' not in p.name];hs=[json.loads(l) for l in (d/'heads.jsonl').read_text().splitlines()];es=read(f/'contact-events.json');g=np.array(s['stack_xy']);floor=s['configuration']['table_surface_z_m'];half=np.array(s['configuration']['cube_half_size_m'])
 b=read(f/'binding.json');ref=read(P/'MlmncE-s0a/retest/binding.json')
 assert b['native_source_sha256']==ref['native_source_sha256'] and b['adapter_source_sha256']==ref['adapter_source_sha256']
 def norm(v):
    c=json.loads(json.dumps(v['configuration']));c.pop('save_path');c.pop('seed')
    for arm in ('left','right','third'):
        kin=c[arm+'_embodiment_config']['curobo_config']['robot_cfg']['kinematics']
        for key in ('urdf_path','collision_spheres'):kin[key]=str(Path(kin[key]).resolve(strict=True))
    return c
 assert norm(b)==norm(ref)
 assert all(b['arguments'][k]==ref['arguments'][k] for k in ('rotation_representation','opening_targets','copy_lag_feedback','observed_holding','include_time','mode','reference'))
 result=dict(seed=s['layout_seed'],passed=r['passed'],stack=t['physical_task_success'],home=t['all_arms_home'],safety=t['safety_abort'],error=r['error'],n=len(ds),proposed=len(hs),validation=r['validation'],timing=r['timing'],held=[],secure=[],release_done=[],airborne=None,near=[None]*3,rejections=[])
 for e in es:
    dest={'HELD':'held','policy_hold':'secure','FREE':'release_done'}.get(e['event'])
    if dest and e.get('arm') not in result[dest]:result[dest].append(e['arm'])
 if ds:
    for z in stream(f,ds[0]['observation_step'],ds[-1]['end_step']):
        pose=np.asarray(z['poses']); held=np.array(z['states'])=='HELD'; bottom=pose[:,2,3]-(abs(pose[:,2,:3])*half).sum(1)
        if result['airborne'] is None and held.all() and (bottom>floor+.005).all():result['airborne']=z['step']
        for a in range(3):
            if held[a] and result['near'][a] is None and np.linalg.norm(pose[a,:2,3]-g)<=.025: result['near'][a]=z['step']
 for v in ds:
    if not v['returned_accepted']:
        result['rejections'].append([v['index'],v['feedback'].get('reason'),(v['feedback'].get('execution') or {}).get('detail')])
 return result
if __name__=='__main__':
 allruns={}
 for d in sorted([*P.glob('MlmncE-s*'),*J.glob('lr1-*')]):
    if (d/'retest/result.json').exists():allruns[d.name]=measure(d)
 (J/'stages.json').write_text(json.dumps(allruns,indent=2))
 for k,v in allruns.items():print(k,v['n'],v['held'],bool(v['airborne']),v['secure'],v['near'],v['release_done'],v['home'],str(v['error']).splitlines()[-1:])

