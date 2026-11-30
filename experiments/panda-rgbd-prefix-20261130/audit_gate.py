"""Independently reconstruct causal handoff inputs from actual request records.

Post-review version adds independent hold/staging adjudication. qualification-v1
retains its original registered auditor and receives a separate read-only report.
"""
import argparse,gzip,hashlib,json,pickle,sys
from pathlib import Path
import numpy as np


def audit(out,src):
    sys.path[:0]=[str(src)]
    import torch
    from policy.robofactory_dp_panda.observation import encode_observation
    from policy.robofactory_dp_panda.request_history import History,fields
    from policy.robofactory_dp_panda.lag_feedback import feedback_vector
    from policy.robofactory_dp_panda.opening import view_descriptor
    read=lambda p:json.loads(p.read_text())
    result=read(out/'result.json');gate=read(out/'gate.json');n=gate['prefix_requests']
    snapshot=torch.load(out/'warmup-gate.pt',map_location='cpu',weights_only=False)
    rows=[read(out/'decisions'/f'decision-{i:06}.json') for i in range(n)]
    def observation(i):
        if i==n:
            meta=read(out/'gate-public.json');file=out/'gate-observation.npz'
        else:
            req=read(out/'decisions'/f'decision-{i:06}-request.json')
            meta=req['observation'];file=out/'decisions'/req['observation_file']
        with np.load(file,allow_pickle=False) as data:
            return dict(meta,images={k:data[k].copy() for k in ('head_camera','left_camera','right_camera','third_camera')},
                        ee=data['ee'].tolist(),state=data['state'].tolist(),control_target=data['control_target'].tolist())
    history=History()
    for row in rows:history.append(*fields(row['payload']),row['feedback'])
    np.testing.assert_array_equal(snapshot['history'],history.vector())
    sequence=[encode_observation(observation(i),include_time=True,rotation_representation='matrix6d') for i in range(n-2,n+1)]
    for k in sequence[0]:
        np.testing.assert_array_equal(snapshot['inputs'][k].numpy(),np.stack([x[k] for x in sequence])[None])
    lag=feedback_vector(observation(n-3))
    np.testing.assert_array_equal(snapshot['inputs']['copy_lag_feedback'].numpy(),lag[None])
    opening=np.append(view_descriptor(observation(0)['images']['head_camera']),np.float32(False))
    np.testing.assert_array_equal(snapshot['inputs']['opening_view'].numpy(),opening[None])
    with (out/'client-state.pkl').open('rb') as f:client=pickle.load(f)
    for index,value in enumerate(sequence):
        for k in value:np.testing.assert_array_equal(client['history'][index][k],value[k])
    for i in range(4):np.testing.assert_array_equal(client['feedback_history'][i],feedback_vector(observation(n-3+i)))
    with gzip.open(out/'physical_trace.json.gz','rt') as f:trace=json.load(f)
    start=rows[0]['observation_step'];end=gate['sim_step']
    assert [r['step'] for r in trace]==list(range(start+1,end+1)),'Incomplete physical journal'
    assert result['recorded_physics_calls']==end-start,'Unrecorded physical steps'
    assert len(trace)>=100 and all(r['states']==['HELD']*3 for r in trace[-100:]),'Handoff hold not stable for last 100 physical steps'
    assert all(r['returned_accepted'] and r['feedback']['accepted'] and not r['feedback']['safety_abort'] for r in rows)
    assert not any(e['op'] in ('begin_release','continue_release') for r in rows for e in r['payload'].get('requests',[]))
    cap=gate['contact'];assert list(cap['states'].values())==['HELD']*3 and cap['pending'] is None and cap['release_adjustment'] is None
    assert snapshot['autonomous_budget']==gate['remaining_requests']==223 and snapshot['autonomous_index']==gate['autonomous_index']==0
    assert snapshot['prefix_requests']==n and snapshot['history_includes_last_completed_request'] is True
    rng_sha=hashlib.sha256(snapshot['generator_state'].numpy().tobytes()).hexdigest()
    assert rng_sha==read(out/'warmup-gate.json')['rng']
    assert result['source_unchanged'] and result['validation']['passed'] and result['timing']['passed']
    from supplemental_audit import verify_hold_and_staging
    staging=verify_hold_and_staging(rows,read(out/'vision-refined.json'),observation(n)['ee'])
    return dict(passed=True,prefix_requests=n,physics_steps=end-start,stable_held_steps_checked=100,
                history_matches_actual_requests=True,all_model_inputs_reconstructed=True,
                lag_and_client_buffers_preserved=True,rng_sha256=rng_sha,remaining_requests=223,
                full_task_success_claimed=False,three_model_pairing_not_yet_executed=True,
                independent_hold_and_staging=staging)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('src',type=Path);a=p.parse_args()
    try:result=audit(a.out,a.src)
    except Exception as e:result=dict(passed=False,error=repr(e))
    with (a.out/'handoff-audit.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result));raise SystemExit(0 if result['passed'] else 1)
