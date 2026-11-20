"""Read-only independent replay of saved physical evidence and video decoding."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np
from .factory_criteria import FactorySpec,ReleaseObservation

SIDES=('left','right','third')

def require(condition,message):
    if not condition:raise ValueError(message)

def verify_evidence(report,trace):
    require(report.get('passed') and report.get('physical_passed') and report.get('finalized'),'Run did not finish successfully')
    require(not report.get('finalization_errors'),'Artifact finalization failed')
    spec=FactorySpec();require(report['parameters']==spec.parameters(),'Unexpected task standard values')
    steps=[row['step'] for row in trace]
    require(len(steps)>2 and all(b==a+1 for a,b in zip(steps,steps[1:])),'Physical trace is not consecutive')
    for row in trace:
        require(all(len(row[k])==3 for k in ('states','poses','jaws','samples','velocities')),'Missing per-arm evidence slots')
        require(all(s in ('FREE','CLOSING','HELD','RELEASING') for s in row['states']),'Invalid recorded grasp state')
        matrices=np.asarray(row['poses'],dtype=float);velocities=np.asarray(row['velocities'],dtype=float)
        require(matrices.shape==(3,4,4) and velocities.shape==(3,6) and np.isfinite(matrices).all()
                and np.isfinite(velocities).all(),'Invalid physical pose/velocity record')
        for jaw in row['jaws']:
            q=np.asarray(jaw['qpos'],dtype=float);targets=np.asarray(jaw['targets'],dtype=float)
            require(q.shape==(2,) and targets.shape==(2,) and np.isfinite(np.r_[q,targets]).all(),'Invalid actual gripper evidence')
    require(not any(s.get('safety_abort') for s in report['stages']),'A safety abort occurred')
    events=report['contact_events']
    starts=[e for e in events if e['event']=='closing']
    require(len(starts)==3 and len({e['step'] for e in starts})==1 and {e['arm'] for e in starts}=={'arm_0','arm_1','arm_2'},'Closing was not authorized at a shared physics timestamp')
    closing=[r for r in trace if r['phase']=='sync_closing']
    require(len(closing)>2 and all(set(r['control_keys'])=={s+'_gripper' for s in SIDES} for r in closing),'Closure did not execute all grippers together')
    jaw=np.array([[np.mean(j['qpos']) for j in r['jaws']] for r in closing])
    require(np.all(jaw[0]-jaw[-1]>.001),'No actual jaw closure on every arm')
    common_close=int(np.sum(np.all(np.diff(jaw,axis=0)<-1e-8,axis=1)))
    require(common_close>=5,'No measured simultaneous three-jaw closing interval')
    require(all(any(e['event']=='HELD' and e.get('arm')=='arm_'+str(i) for e in events) for i in range(3)),'Missing real held contact transition')
    result=dict(common_actual_closing_steps=common_close,closing_steps=len(closing),maxima={})
    for row in trace:
        for i,sample in enumerate(row['samples']):
            require(sample is not None or row['states'][i]=='FREE','Missing active contact evidence')
            if sample is None:continue
            require(sample['arm']=='arm_'+str(i) and sample['step']==row['step'],'Contact evidence arm/time mismatch')
            require(len(sample['fingers'])==2,'Missing finger contact evidence')
            m=result['maxima'].setdefault('arm_'+str(i),dict(force_N=0.,depth_m=0.,max_slip_m=0.,max_turn_rad=0.))
            for finger in sample.get('fingers',[]):
                force,depth=finger['force_N'],finger['depth_m']
                require(np.isfinite([force,depth]).all() and 0<=force<=10 and 0<=depth<=.001,'Original finger force/depth bound violated')
                m['force_N']=max(m['force_N'],finger['force_N']);m['depth_m']=max(m['depth_m'],finger['depth_m'])
            slip,turn=sample.get('slip_m',0.),sample.get('turn_rad',0.)
            require(np.isfinite([slip,turn]).all() and 0<=slip<=.003 and 0<=turn<=.05,'Original held slip/turn bound violated')
            m['max_slip_m']=max(m['max_slip_m'],sample.get('slip_m',0.));m['max_turn_rad']=max(m['max_turn_rad'],sample.get('turn_rad',0.))
            support=sample.get('support_sample')
            if support is not None:
                require(support['step']==row['step'] and np.isfinite(support['force_N']) and 0<=support['force_N']<=10,'Invalid support force evidence')
                require(all(np.isfinite(p['separation']) and p['separation']>=-.001 for p in support['points']),'Original support depth bound violated')
    if report['stop_after']=='grasp':return result
    for phase in ('sync_prelift','sync_secure','sync_lift'):
        rows=[r for r in trace if r['phase']==phase]
        require(len(rows)>2 and all(set(r['control_keys'])=={s+t for s in SIDES for t in ('_arm','_gripper')} for r in rows),'Missing simultaneous six-channel '+phase)
        require(all(r['states']==['HELD']*3 for r in rows),'Lost grasp during '+phase)
        if phase!='sync_secure':
            zs=np.array([[m[2][3] for m in r['poses']] for r in rows])
            common=int(np.sum(np.all(np.diff(zs,axis=0)>1e-8,axis=1)))
            require(common>=5,'No measured simultaneous three-cube lift interval')
            result[phase]=dict(steps=len(rows),common_rising_steps=common,actual_rise_m=(zs[-1]-zs[0]).tolist())
    require(min(report['actual_lifts_m'])>=.08,'Insufficient actual pickup lift')
    initial=next(s for s in report['stages'] if s['label']=='initial')
    lifted=next(s for s in report['stages'] if s['label']=='sync_lift')
    measured=[b[2]-a[2] for a,b in zip(initial['poses'],lifted['poses'])]
    require(np.allclose(measured,report['actual_lifts_m'],atol=1e-9,rtol=0),'Reported lift does not match measured stage poses')
    actual_lift=next((r for r in trace if r['step']==lifted['step']),None)
    require(actual_lift is not None and actual_lift['phase']=='sync_lift'
            and np.allclose(lifted['poses'],np.asarray(actual_lift['poses'])[:,:3,3],atol=1e-8,rtol=0),'Lift stage is not tied to physical trace')
    if report['stop_after']=='lift':return result
    require(report.get('full_task_passed') and report.get('actual_stack_levels')==3,'Full three-layer task not passed')
    by_step={r['step']:r for r in trace}
    releases=[]
    for i in range(3):
        for phase in (f'place_{i}',f'withdraw_{i}'):
            rows=[r for r in trace if r['phase']==phase]
            require(bool(rows),'Missing actual '+phase+' execution')
            for row in rows:require(all(row['states'][j]=='HELD' for j in range(i+1,3)),'Waiting arm lost/released its cube')
        released=next(s for s in report['stages'] if s['label']==f'arm_{i}_released')
        withdrawn=next(s for s in report['stages'] if s['label']==f'arm_{i}_home')
        for stage,phase in ((released,f'place_{i}'),(withdrawn,f'withdraw_{i}')):
            physical=by_step.get(stage['step'])
            require(physical is not None and physical['phase']==phase and stage['states']==physical['states']
                    and np.allclose(stage['poses'],np.asarray(physical['poses'])[:,:3,3],atol=1e-8,rtol=0),'Stage does not match actual physical frame')
        require(released['states'][i]=='FREE' and withdrawn['states'][i]=='FREE' and not any(withdrawn['contacts'][i]),'Cube is still supported by robot')
        require(released['step']<withdrawn['step'],'Missing withdrawal after release')
        free_events=[e for e in events if e['event']=='FREE' and e.get('arm')=='arm_'+str(i)]
        require(len(free_events)==1 and free_events[0]['step']<=released['step']
                and free_events[0]['step'] in by_step and by_step[free_events[0]['step']]['phase']==f'place_{i}','Missing measured release transition')
        releases.append(released['step'])
    require(releases==sorted(set(releases)),'Incorrect stacking release order')
    observation=report['released_observation'];require(len(observation)==125,'Expected half-second released observation')
    actual=trace[-125:]
    last_home=max(s['step'] for s in report['stages'] if s['label'] in [f'arm_{i}_home' for i in range(3)])
    require(actual[0]['step']==last_home+1 and all(r['phase']=='released_observation' for r in actual),'Observation is not immediately after final withdrawal')
    for saved,physical in zip(observation,actual):
        require(saved['step']==physical['step'] and np.array_equal(saved['poses'],physical['poses'])
                and saved['free']==[s=='FREE' for s in physical['states']]
                and saved['no_arm_contact']==physical.get('no_arm_contact'),'Observation does not match final physical trace')
    physics=report['physical_parameters']
    require(physics['scene']==dict(enable_pcm=False,enable_tgs=True) and abs(physics['dt']-.004)<1e-9,'Physical solver/timestep changed')
    require(all(abs(c['mass']-.05)<1e-7 and np.allclose(c['half_size'],.025,atol=1e-8,rtol=0) for c in physics['cubes']),'Cube mass or size changed')
    require(len(physics['cubes'])==3 and len(physics['fingers'])==3,'Incomplete physical parameter evidence')
    for fingers in physics['fingers']:
        require(len(fingers)==2,'Missing original jaw asset')
        for finger in fingers:
            require(abs(finger['mass']-1)<1e-6 and bool(finger['shapes']),'Finger mass/shape changed')
            for shape in finger['shapes']:
                actual=[shape[k] for k in ('static_friction','dynamic_friction','restitution','contact_offset','rest_offset')]
                require(np.allclose(actual,[.3,.3,.1,.01,0],atol=1e-6,rtol=0),'Original finger material/contact offset changed')
    monitor=ReleaseObservation(start_step=observation[0]['step']-1,goal_xy=physics['goal_xy'],table_z=physics['table_z'],spec=spec)
    for row in observation:monitor.observe(row['step'],.004,row['poses'],free=row['free'],no_arm_contact=row['no_arm_contact'])
    require(monitor.passed,'Independent released geometry replay failed')
    result['final_geometry']=monitor.last_result
    return result

def verify_directory(path):
    path=Path(path);report=json.loads((path/'result.json').read_text())
    with gzip.open(path/'physical_trace.json.gz','rt') as f:trace=json.load(f)
    for name,digest in report['source_sha256'].items():
        require(hashlib.sha256((path/'source'/name).read_bytes()).hexdigest()==digest,'Source snapshot hash mismatch: '+name)
    result=verify_evidence(report,trace)
    import cv2
    capture=cv2.VideoCapture(str(path/'factory_stack.mp4'));count=0
    try:
        require(capture.isOpened(),'Video cannot be opened')
        while True:
            ok,frame=capture.read()
            if not ok:break
            require(frame.shape==(480,640,3),'Unexpected video dimensions');count+=1
    finally:capture.release()
    require(count==report['video_frames'] and count>0,'Video did not decode completely')
    return dict(path=str(path),seed=report['seed'],full_task_passed=report['full_task_passed'],video_frames_decoded=count,**result)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('directories',nargs='+');a=ap.parse_args()
    print(json.dumps([verify_directory(p) for p in a.directories],indent=2,allow_nan=False))
