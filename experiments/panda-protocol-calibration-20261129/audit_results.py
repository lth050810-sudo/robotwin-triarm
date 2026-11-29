"""Read-only post-run evidence: GT geometry is never imported by the rollout."""
from pathlib import Path
import gzip,json,hashlib,sys
import numpy as np

E=Path(__file__).resolve().parent
B=Path('/mnt/yy2607004_hs/robotwin-triarm')
RUNS=B/E.name/'runs'
read=lambda p:json.loads(p.read_text())
digest=lambda obj:hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def stream(path):
    with gzip.open(path,'rt') as f:
        dec=json.JSONDecoder();buf=''
        while True:
            buf=buf.lstrip(' \n\r\t[,')
            try:row,k=dec.raw_decode(buf)
            except ValueError:
                chunk=f.read(262144)
                if not chunk:return
                buf+=chunk;continue
            buf=buf[k:];yield row

def rows(folder):
    return [read(p) for p in sorted((folder/'decisions').glob('decision-*.json'))
            if not p.name.endswith('-request.json')]

def logs(p):return [json.loads(s) for s in p.read_text().splitlines()] if p.exists() else []

def public_hash(folder,i):
    name=f'decision-{i:06}'
    obs=read(folder/'decisions'/(name+'-request.json'))['observation']
    h=hashlib.sha256(json.dumps(obs,sort_keys=True).encode())
    with np.load(folder/'decisions'/(name+'.npz'),allow_pickle=False) as a:
        for k in sorted(a.files):
            x=a[k];h.update(k.encode());h.update(str((x.dtype,x.shape)).encode());h.update(x.tobytes())
    return h.hexdigest()

def score(run):
    d=run/'retest';result=read(d/'result.json');rs=rows(d)
    preds=[read(p) for p in sorted(d.glob('prediction-*.json'))];heads=logs(run/'heads.jsonl')
    layout=read(d/'decisions/session.json')['layout'];half=np.array(layout['configuration']['cube_half_size_m'])
    table=layout['configuration']['table_surface_z_m'];goal=np.asarray(layout['stack_xy'])
    steps={p['observation_step'] for p in preds}|{r['end_step'] for r in rs}
    geometry={};best=[0,0];streak=[0,0];prev=None;frames=0;discontinuities=[];gate_physics=None
    gate_step=preds[33]['observation_step'] if len(preds)>33 else None
    for frame in stream(d/'physical_trace.json.gz'):
        step=frame['step'];frames+=1
        if prev is not None and step!=prev+1:discontinuities.append([prev,step])
        poses=np.asarray(frame['poses']);vel=np.asarray(frame['velocities']);states=frame['states']
        radius=np.abs(poses[:,2,:3])@half;z=poses[:,2,3]
        gaps=1000*(z-radius-np.r_[table,(z+radius)[:2]])
        xy=1000*np.linalg.norm(poses[:,:2,3]-np.vstack([goal,poses[:2,:2,3]]),axis=1)
        if step in steps:geometry[step]=dict(gaps_mm=gaps.tolist(),errors_xy_mm=xy.tolist(),states=states)
        if step==gate_step:
            gate_physics=digest({k:frame[k] for k in ('poses','velocities','states','jaws','arm_feedback','samples')})
        # Keep the earlier independent blue/red stability thresholds and the
        # requirement that later blocks remain held during first-placement proof.
        blue=(states==['FREE','HELD','HELD'] and xy[0]<25 and abs(gaps[0])<1
              and np.linalg.norm(vel[0,:3])<.005 and np.linalg.norm(vel[0,3:])<.1)
        red=(states==['FREE','FREE','HELD'] and abs(gaps[1])<=1 and abs(gaps[0])<=1 and xy[1]<25
             and (np.linalg.norm(vel[:2,:3],axis=1)<.005).all()
             and (np.linalg.norm(vel[:2,3:],axis=1)<.1).all())
        for i,ok in enumerate((blue,red)):
            streak[i]=(streak[i]+1 if prev==step-1 else 1) if ok else 0
            best[i]=max(best[i],streak[i])
        prev=step
    events=[];first=[None]*3;free=[False]*3;ticket_completed=[False]*3;first_free=[None]*3;leaks=[]
    for i,p in enumerate(preds):
        h=heads[i];rec=rs[i] if i<len(rs) else None;pr=p['prediction']
        f=rec['feedback'] if rec else None
        event=dict(event=i,step=p['observation_step'],kind=pr['kind'],members=pr['members'],support=pr['support'],
                   duration=pr['duration'],submitted=rec is not None,accepted=rec['returned_accepted'] if rec else None,
                   action_scores=h.get('selection_logits'),member_scores=h.get('r33_member',h.get('member_logits')),
                   support_scores=h.get('r33_support',h.get('support_logits')),
                   reason=(f.get('detail') or f.get('reason')) if f else result['error'],
                   executed_steps=f.get('executed_steps') if f else 0,geometry=geometry.get(p['observation_step']))
        if rec:
            reqfile=d/'decisions'/f'decision-{i:06}-request.json'
            obs=read(reqfile)['observation']
            if 'gap_m' in json.dumps(obs.get('previous_result')):leaks.append(i)
            cap=f.get('policy_contact') or {}
            for a in range(3):
                for q in rec['payload'].get('requests',[]):
                    if rec['returned_accepted'] and q['op']=='begin_release' and q['arm']==f'arm_{a}' and first[a] is None:first[a]=i
                    if (rec['returned_accepted'] and q['op'] in ('begin_release','continue_release')
                            and q['arm']==f'arm_{a}' and cap.get('pending') is None
                            and cap.get('states',{}).get(f'arm_{a}')=='FREE'):
                        ticket_completed[a]=True
                if first[a] is not None and cap.get('states',{}).get(f'arm_{a}')=='FREE':
                    free[a]=True
                    if first_free[a] is None:first_free[a]=i
        if i>=33:events.append(event)
    terminal=result['terminal']
    summary=dict(model=run.name.rsplit('-',1)[0],seed=int(run.name.rsplit('-',1)[1]),
        requests=len(rs),predictions=len(preds),first_release_event=first,physical_free_observed=free,
        first_free_event=first_free,release_ticket_completed=ticket_completed,
        blue_stable_steps=best[0],red_stable_steps=best[1],blue_stable=best[0]>=100,red_stable=best[1]>=100,
        physical_stack=terminal.get('physical_task_success'),all_home=terminal.get('all_arms_home'),
        complete=result['passed'],terminal=terminal,error=result['error'],timing=result['timing'],
        source_unchanged=result['source_unchanged'],frames=frames,trace_discontinuities=discontinuities,
        gap_leaks=leaks,events=events,gate_physics=gate_physics,
        prefix_payload_sha=digest([r['payload'] for r in rs[:33]]),
        prefix_execution_sha=digest([{k:r[k] for k in ('observation_step','end_step','returned_accepted')} for r in rs[:33]]),
        prefix_public_sha=[public_hash(d,i) for i in range(min(33,len(rs)))],
        gate=read(run/'gate.json') if (run/'gate.json').exists() else None)
    return summary

if __name__=='__main__':
    target=E/'analysis';target.mkdir(exist_ok=True)
    for run in sorted(RUNS.iterdir()):
        dest=target/(run.name+'.json')
        if dest.exists() or not (run/'retest/result.json').exists():continue
        result=score(run);dest.write_text(json.dumps(result,indent=2))
        print(run.name,'blue/red stable',result['blue_stable_steps'],result['red_stable_steps'],
              'releases',result['first_release_event'],'complete',result['complete'],flush=True)
