"""Event-level physical and protocol evidence for the identical-prefix handoffs."""
from pathlib import Path
import json
import sys
import numpy as np

J=Path(__file__).resolve().parent;B=J.parent
sys.path.insert(0,str(B/'panda-hold-window-20261121-R5'))
from window_eval import stream,read,records,state_key,public_key
names=['qpos','ee','begin_close','continue_close','hold','continue_hold','begin_release','continue_release']
def score(d,original,cut):
    result=read(d/'result.json')
    assert result['validation']['passed'] and result['source_unchanged']
    rows=records(d/'decisions')
    heads=[json.loads(l) for l in (d.parent/'heads.jsonl').read_text().splitlines()]
    start=rows[cut]['observation_step'] if len(rows)>cut else rows[-1]['end_step'];end=rows[-1]['end_step']
    layout=read(d/'decisions/session.json')['layout']
    points={};min_gap=None;geometry=None;stable=best=0
    begin=[];cont=[]
    for frame in stream(d,start,end):
        m=np.asarray(frame['poses'][0]);config=layout['configuration']
        xy=float(1000*np.linalg.norm(m[:2,3]-layout['stack_xy']))
        gap=float(1000*(m[2,3]-abs(m[2,:3])@config['cube_half_size_m']-config['table_surface_z_m']))
        step=frame['step']; held=frame['states'][0]=='HELD'
        points[step]=dict(xy_mm=xy,gap_mm=gap,states=frame['states'])
        if held and xy<=25:
            min_gap=gap if min_gap is None else min(min_gap,gap)
            if -1<=gap<=.3 and geometry is None:geometry=step
        vel=np.asarray(frame['velocities'][0])
        if frame['states'][0]=='FREE' and abs(gap)<1 and xy<25 and np.linalg.norm(vel[:3])<.005 and np.linalg.norm(vel[3:])<.1:
            stable+=1;best=max(stable,best)
        else:stable=0
    assert points[start]['states']==['HELD']*3 and points[start]['xy_mm']<=25
    earlier=records(original/'decisions')
    secure=next(r for r in rows if r['returned_accepted'] and r['payload'].get('requests',[{}])[0].get('op')=='hold')
    decision_steps={r['observation_step'] for r in rows[secure['index']+1:cut+1]}|{start}
    first=next(f for f in stream(d,secure['end_step'],start)
               if f['step'] in decision_steps and f['states'][0]=='HELD' and np.linalg.norm(np.asarray(f['poses'][0])[:2,3]-layout['stack_xy'])<=.025)
    assert first['step']==start
    tail=[]
    for h in heads[cut:]:
        i=h['index'];r=rows[i] if i<len(rows) else None;p=read(d/f'prediction-{i:06}.json')
        pre=p['observation_step'];post=r['end_step'] if r else pre
        c=(read(d/'decisions'/f'decision-{i:06}-request.json')['observation']['contact'] if r else rows[-1]['feedback']['policy_contact'])
        payload=r['payload'] if r else {}
        req=payload.get('requests',[]);mem=h['selected_members']
        reason=(r['feedback'].get('reason') if r else result['error'].splitlines()[-1])
        detail=((r['feedback'].get('execution') or {}).get('detail') if r else None)
        if r and r['returned_accepted'] and req and req[0].get('object')=='block_0':
            if req[0]['op']=='begin_release':begin.append(i)
            if req[0]['op']=='continue_release':cont.append(i)
        tail.append(dict(i=i,action=names[h['selected_kind']],members=mem,support=p['prediction']['support'],pending=c['pending'],before=points[pre],after=points[post],steps=post-pre,accepted=r['returned_accepted'] if r else None,reason=reason,detail=detail))
    different=None
    for r in rows:
        i=r['index']
        if i>=len(earlier) or any(r[k]!=earlier[i][k] for k in ('observation_step','payload','returned_accepted','end_step')):
            different=i;break
    if d.parent.name=='0-R8':
        assert len(rows)==len(earlier) and different is None
        assert heads[-1]['selected_kind']==json.loads((original.parent/'heads.jsonl').read_text().splitlines()[-1])['selected_kind']
    bad=next((t for t in tail if t['accepted'] is not True or t['detail']),None)
    left=next((t['i'] for t in tail if t['before']['xy_mm']<=25<t['after']['xy_mm']),None)
    return dict(start_step=start,handoff=points[start],first_payload_diff=different,decision_count=len(heads),first_exit_by_decision=left,
                min_held_gap_in_zone_mm=min_gap,geometry_step=geometry,begin=begin,cont=cont,stable=bool(begin and best>=100),stable_steps=best,whole=result['passed'],timing=result['timing'],first_invalid=bad,tail=tail)
def main():
    out={}
    for l,cut in [('0',33),('16',40)]:
        original=B/'panda-immediate-R8'/f'r2-history-{l}'/'retest'
        ds=[J/f'{l}-{k}' for k in ('R8','R10')]
        gates=[read(d/'switch.json') for d in ds];assert gates[0]==gates[1]
        gates2=[read(d/'input-gate.json') for d in ds];assert gates2[0]==gates2[1]
        step=gates2[0]['step'];physical=[state_key(d,step) for d in [original,*[x/'retest' for x in ds]]]
        assert physical[1] and physical[1]==physical[2]
        if l=='0':assert physical[0]==physical[1]
        peers=[d/'retest' for d in ds]
        assert public_key(peers[0],cut)==public_key(peers[1],cut)
        archives=records(original/'decisions')
        for i in range(cut):
            def prefix(folder):
                row=read(folder/'decisions'/f'decision-{i:06}.json')
                return [row[k] for k in ('payload','returned_accepted','observation_step','end_step')]
            a,b=[prefix(p) for p in peers]
            assert a==b and a[:2]==[archives[i][k] for k in ('payload','returned_accepted')]
        arch_step=archives[cut]['observation_step']
        old=next(stream(original,arch_step,arch_step))
        fresh=next(stream(peers[0],step,step))
        mm=1000*np.linalg.norm(np.array(old['poses'][0])[:3,3]-np.array(fresh['poses'][0])[:3,3])
        vals={k:score(d/'retest',original,cut) for k,d in zip(('R8','R10'),ds)}
        vals['gate']=dict(**gates2[0],physical_digest=physical[1],rng=gates[0]['rng'],equal_model_inputs=list(gates[0]['inputs']),
                          archive_public_exact=public_key(original,cut)==public_key(peers[0],cut),archive_step=arch_step,
                          archive_physics_exact=state_key(original,arch_step)==physical[1],blue_position_delta_from_archive_mm=float(mm))
        out[l]=vals
    (J/'comparison.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
