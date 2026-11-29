"""Add physical end-state and stop-stage evidence without changing verdicts."""
import json
import numpy as np
from audit_results import E, RUNS, read, rows, stream

def enrich(run):
    destination=E/'analysis'/(run.name+'.json')
    summary=read(destination)
    if summary.get('end_state_audit_version')==1:return
    rs=rows(run/'retest')
    events=summary['events']
    if not events:
        names=('move_qpos','move_ee','begin_close','continue_close','hold','continue_hold','begin_release','continue_release')
        failures=[r for r in rs if not r['returned_accepted']] or rs[-1:]
        events=[]
        for r in failures:
            payload=r['payload'];fb=r['feedback'];move=payload['kind']=='move'
            name='move_'+payload['action_type'] if move else payload['requests'][0]['op']
            requests=payload.get('holding',[]) if move else payload['requests']
            events.append(dict(event=r['index'],step=r['observation_step'],kind=names.index(name),
                               members=[any(q['arm']==f'arm_{a}' for q in requests) for a in range(3)],
                               support=[any(q['arm']==f'arm_{a}' and 'support' in q for q in requests) for a in range(3)],
                               submitted=True,accepted=r['returned_accepted'],executed_steps=fb['executed_steps'],
                               reason=fb.get('detail') or fb.get('reason'),action_scores=None,member_scores=None,support_scores=None,
                               phase='frozen_R8_prefix',scores_applicable=False))
        summary['prefix_events']=events
    layout=read(run/'retest/decisions/session.json')['layout']
    half=np.asarray(layout['configuration']['cube_half_size_m'])
    table=layout['configuration']['table_surface_z_m'];goal=np.asarray(layout['stack_xy'])
    needed={rs[e['event']]['end_step'] for e in events if e['submitted']}
    needed.update(e['step'] for e in events if 'geometry' not in e)
    end={};samples={}
    for frame in stream(run/'retest/physical_trace.json.gz'):
        if frame['step'] not in needed:continue
        poses=np.asarray(frame['poses']);radius=np.abs(poses[:,2,:3])@half;z=poses[:,2,3]
        gaps=1000*(z-radius-np.r_[table,(z+radius)[:2]])
        xy=1000*np.linalg.norm(poses[:,:2,3]-np.vstack([goal,poses[:2,:2,3]]),axis=1)
        end[frame['step']]=dict(gaps_mm=gaps.tolist(),errors_xy_mm=xy.tolist(),states=frame['states'])
        samples[frame['step']]=[None if s is None else {k:s[k] for k in ('step','arm','state','slip_m','turn_rad') if k in s}
                                for s in frame['samples']]
    assert needed<=set(end), ('missing physical endpoints',run.name,needed-set(end))
    for event in events:
        if 'geometry' not in event:event['geometry']=end[event['step']]
        if event['submitted']:
            record=rs[event['event']];feedback=record['feedback'];execution=feedback.get('execution') or {}
            event.update(end_step=record['end_step'],end_geometry=end[record['end_step']],
                         end_grasp_samples=samples[record['end_step']],
                         end_contact_states=(feedback.get('policy_contact') or {}).get('states'),
                         stop_stage=execution.get('stage'),safety_abort=feedback.get('safety_abort'),
                         top_reason=feedback.get('reason'))
            assert record['end_step']-record['observation_step']==event['executed_steps']
            if event['executed_steps']==0:
                assert event['geometry']==event['end_geometry']
        else:
            event.update(end_step=event['step'],end_geometry=event['geometry'],
                         end_grasp_samples=None,end_contact_states=None,stop_stage='decode_before_submission',
                         safety_abort=None,top_reason=None)
    summary['end_state_audit_version']=1
    destination.write_text(json.dumps(summary,indent=2))
    print(run.name,'end-state evidence added; original verdicts unchanged',flush=True)

if __name__=='__main__':
    for summary in sorted((E/'analysis').glob('*.json')):
        enrich(RUNS/summary.stem)
