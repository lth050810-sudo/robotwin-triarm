"""Independently bind privileged teacher calculations to saved causal requests."""
from pathlib import Path
from copy import deepcopy
import gzip,json,math
import numpy as np

def check_geometry_context(audit,template,row,obs,frame,*,descent_fraction=1.):
    from envs.task_support.stack_blocks_triarm.stack_support import corners
    snap=audit['snapshot'];i=template['_teacher_final_descent'];cap=row['capability_before']
    if descent_fraction not in (.5,1.) or descent_fraction!=template.get('_teacher_nominal_fraction',1.):
        raise ValueError('Geometry descent fraction differs from registered static candidate')
    if (row['positive_label'] is not True or audit['index']!=row['index'] or snap['request_index']!=row['index']
            or audit['label']!=template['label'] or snap['index']!=i or snap['arm']!=f'arm_{i}'
            or snap['object']!=f'block_{i}' or snap['support']!=('table' if i==0 else f'block_{i-1}')
            or snap['episode_generation']!=cap['episode_generation'] or snap['sequence']!=cap['next_sequence']
            or snap['sim_step']!=row['observation_step'] or snap['sim_time']!=row['observation_time']
            or frame['step']!=row['observation_step']):raise ValueError('Geometry audit causal identity mismatch')
    original=deepcopy(template)
    for key in ('label','support_arms','_teacher_final_descent'):original.pop(key)
    original.pop('_teacher_nominal_fraction',None)
    if audit['original_candidate']!=original or audit['public_payload']!=row['payload']:
        raise ValueError('Geometry candidate or executed public request changed')
    sample=frame['samples'][i]['support_sample']
    if (frame['samples'][i]['state']!='HELD' or sample['step']!=snap['sim_step']
            or not np.array_equal(snap['object_matrix'],frame['poses'][i])
            or (i>0 and not np.array_equal(snap['support_matrix'],frame['poses'][i-1]))
            or (i==0 and snap['support_matrix'] is not None)):
        raise ValueError('Geometry snapshot differs from actual pre-action physical frame')
    gap=snap['bottom_m']-snap['height_m'];descent=max(0.,gap-.0002)*descent_fraction
    measured_bottom=float(corners(frame['poses'][i])[:,2].min())
    measured_height=.740 if i==0 else float(corners(frame['poses'][i-1])[:,2].max())
    pairs=[(snap['bottom_m'],sample['bottom_m']),(snap['height_m'],sample['height_m']),
           (snap['bottom_m'],measured_bottom),(snap['height_m'],measured_height),
           (snap['gap_m'],gap),(audit['descent_m'],descent),(audit['clearance_m'],.0002)]
    if not -.001<=gap<=.03 or any(not math.isfinite(a) or not math.isfinite(b) or abs(a-b)>1e-12 for a,b in pairs):
        raise ValueError('Geometry arithmetic differs from validated saved support evidence')
    return original,gap,descent

def check_geometry_record(audit,template,row,obs,frame):
    original,gap,descent=check_geometry_context(audit,template,row,obs,frame)
    i=template['_teacher_final_descent']
    poses=np.asarray(obs['ee'],dtype=float).copy();poses[i,2]-=descent;expected=deepcopy(original)
    expected['action_type']='ee';expected['action']=[];expected['holding']=[]
    for k in range(3):
        arm=f'arm_{k}';grip=original['action'][8*k+7]
        if obs['contact']['states'][arm]=='HELD':
            grip=obs['contact']['gripper_targets'][arm];held=dict(arm=arm,object=f'block_{k}')
            if k in template['support_arms']:held['support']='table' if k==0 else f'block_{k-1}'
            expected['holding'].append(held)
        expected['action'].extend(poses[k].tolist()+[grip])
    actual=deepcopy(row['payload']);action=actual.pop('action');wanted=expected.pop('action')
    if actual!=expected or not np.allclose(action,wanted,rtol=0,atol=1e-12) or not np.allclose(audit['target_pose'],poses[i],rtol=0,atol=1e-12):
        raise ValueError('Public action does not match declared geometry-only final correction')
    return True

def audit_teacher_geometry(path):
    path=Path(path);binding=json.loads((path/'binding.json').read_text())
    if binding['teacher_version']=='scripted-teacher-v3-local-top-v1':
        from local_top_audit import audit_local_top_teacher
        return audit_local_top_teacher(path)
    if binding['teacher_version']=='scripted-teacher-v3-local-base-v1':
        from local_base_audit import audit_local_base_teacher
        return audit_local_base_teacher(path)
    if binding['teacher_version']!='scripted-teacher-v4':return None
    if binding['configuration']['domain_randomization']['random_table_height']!=0:
        raise ValueError('Geometry audit requires the frozen 0.740m table plane')
    audit=json.loads((path/'teacher-audit.json').read_text());records=audit.get('geometry',[])
    templates=[t for t in binding['script'] if '_teacher_final_descent' in t]
    if len(records)!=3 or [t['_teacher_final_descent'] for t in templates]!=[0,1,2]:
        raise ValueError('Missing three ordered teacher geometry decisions')
    with gzip.open(path/'physical_trace.json.gz','rt') as f:frames={r['step']:r for r in json.load(f)}
    proof=[]
    for record,template in zip(records,templates):
        stem=f'decision-{record["index"]:06d}'
        row=json.loads((path/'decisions'/(stem+'.json')).read_text())
        issued=json.loads((path/'decisions'/(stem+'-request.json')).read_text())
        obs=issued['observation']
        if set(obs)!={'instruction','goal_xy_m','sim_step','sim_time','physics_dt','contact','previous_result'}:
            raise ValueError('Private geometry leaked into saved model metadata')
        with np.load(path/'decisions'/(stem+'.npz'),allow_pickle=False) as arrays:
            if set(arrays.files)!={'head_camera','left_camera','right_camera','third_camera','state','control_target','ee'}:
                raise ValueError('Unexpected saved model arrays')
            obs=dict(obs,ee=arrays['ee'].tolist())
        check_geometry_record(record,template,row,obs,frames[row['observation_step']])
        proof.append(dict(index=row['index'],label=record['label'],gap_m=record['snapshot']['gap_m'],descent_m=record['descent_m']))
    return dict(passed=True,requests=proof,private_geometry_excluded_from_model_observations=True)
