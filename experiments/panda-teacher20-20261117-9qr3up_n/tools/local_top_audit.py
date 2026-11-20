"""Independent saved-request and URDF FK audit of the seed10 local top endpoint."""
from pathlib import Path
from copy import deepcopy
import gzip,hashlib,importlib.util,json
import numpy as np
from geometry_audit import check_geometry_context

def check_local_top_record(audit,template,row,obs,frame,fk):
    from envs.task_support.stack_blocks_triarm.stack_support import corners
    from envs.robot.triarm_contact_motion import _rotation_error
    original,gap,descent=check_geometry_context(audit,template,row,obs,frame)
    if template['_teacher_final_descent']!=2:raise ValueError('Local endpoint must be final top target')
    k=audit['kinematics'];start=np.asarray(k['q_start'],float);end=np.asarray(k['q_end'],float)
    saved=np.asarray(k['chord_anchors'],float);ik=np.asarray(k['ik_joint_samples'],float)
    measured=np.asarray(k['measured_anchor'],float);delta=np.array([0.,0.,-descent])
    indices=k['joint_indices'];full=np.asarray(k['full_q_start'],float)
    if (start.shape!=(7,) or end.shape!=(7,) or saved.shape!=(201,4,4) or ik.shape!=((251 if descent>0 else 1),7)
            or len(indices)!=7 or len(set(indices))!=7 or full.ndim!=1
            or any(type(i) is not int or not 0<=i<len(full) for i in indices)
            or not np.isfinite(np.r_[start,end,saved.ravel(),ik.ravel(),full]).all()
            or not np.array_equal(start,full[indices]) or not np.allclose(start,obs['state'][16:23],rtol=0,atol=1e-7)
            or not np.array_equal(full,frame['arm_feedback'][2]['qpos'])
            or not np.array_equal(start,frame['arm_feedback'][2]['tracking']['measured'])
            or not np.allclose(ik[0],start,rtol=0,atol=1e-7) or not np.array_equal(ik[-1],end)
            or np.max(abs(end-start))>.05 or not 0<=descent<=.003
            or not np.allclose(k['delta'],delta,rtol=0,atol=1e-12)
            or not np.array_equal(measured,frame['samples'][2]['anchor_matrix'])):
        raise ValueError('Local endpoint audit does not match measured state or declared IK endpoint')
    expected_pose=np.asarray(obs['ee'][2],float).copy();expected_pose[2]-=descent
    if not np.allclose(audit['target_pose'],expected_pose,rtol=0,atol=1e-12):raise ValueError('Local target is not the declared vertical correction')
    anchors=np.array([fk((1-u)*start+u*end) for u in np.linspace(0,1,201)])
    if anchors.shape!=saved.shape or not np.isfinite(anchors).all() or not np.allclose(anchors,saved,rtol=0,atol=2e-6):
        raise ValueError('Saved local FK differs from independent frozen-URDF calculation')
    if not np.allclose(anchors[0],measured,rtol=0,atol=2e-6):raise ValueError('Independent FK differs from physical anchor')
    expected=measured[:3,3]+np.linspace(0,1,201)[:,None]*delta
    errors=np.linalg.norm(anchors[:,:3,3]-expected,axis=1)
    turns=np.array([_rotation_error(a[:3,:3],measured[:3,:3]) for a in anchors])
    objects=anchors@(np.linalg.inv(measured)@np.asarray(audit['snapshot']['object_matrix']))
    gaps=np.array([corners(m)[:,2].min()-audit['snapshot']['height_m'] for m in objects])
    upward=float(np.max(objects[:,2,3]-objects[0,2,3]))
    if errors.max()>.00005 or errors[-1]>.00002 or turns.max()>.0003 or gaps.min()<min(.0001,gap)-1e-9 or upward>.00002:
        raise ValueError('Independent local FK leaves the declared conservative corridor')
    payload=deepcopy(original);payload['action_type']='qpos';payload['action'][16:23]=end.tolist();payload['holding']=[]
    for i in range(3):
        arm=f'arm_{i}'
        if obs['contact']['states'][arm]=='HELD':
            payload['action'][8*i+7]=obs['contact']['gripper_targets'][arm]
            held=dict(arm=arm,object=f'block_{i}')
            if i in template['support_arms']:held['support']='table' if i==0 else f'block_{i-1}'
            payload['holding'].append(held)
    if payload!=row['payload']:raise ValueError('Actual public qpos request differs from audited local endpoint')
    return dict(passed=True,index=row['index'],label=audit['label'],gap_m=gap,descent_m=descent,
                minimum_predicted_gap_m=float(gaps.min()),independent_fk_max_translation_error_m=float(errors.max()),
                independent_fk_max_rotation_error_rad=float(turns.max()),maximum_predicted_upward_m=upward,
                scope='independent frozen-URDF endpoint/chord audit; full native physical acceptance is separately required')

def audit_local_top_teacher(path):
    path=Path(path);job=path.parent.parent;binding=json.loads((path/'binding.json').read_text())
    if binding['teacher_version']!='scripted-teacher-v3-local-top-v1' or binding['configuration']['domain_randomization']['random_table_height']!=0:
        raise ValueError('Unsupported local teacher geometry configuration')
    audit=json.loads((path/'teacher-audit.json').read_text());records=audit.get('geometry',[])
    templates=[t for t in binding['script'] if '_teacher_final_descent' in t]
    if len(records)!=1 or len(templates)!=1 or templates[0]['_teacher_final_descent']!=2:
        raise ValueError('Require exactly one private local top endpoint record')
    analysis=job/'evidence/seed13-coalesce-fk-analysis.py'
    if hashlib.sha256(analysis.read_bytes()).hexdigest()!='4f0a710aeb0fd775f9c9498286eee08e5aaf0d1e46f938cd8023ea47aedfc6f6':
        raise ValueError('Frozen independent URDF FK implementation changed')
    spec=importlib.util.spec_from_file_location('_teacher20_independent_fk',analysis)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    urdf=job/'src/assets/embodiments/franka-panda/panda.urdf'
    if hashlib.sha256(urdf.read_bytes()).hexdigest()!=binding['configuration']['robot_metadata']['asset_sha256']['panda.urdf']:
        raise ValueError('Runtime Panda URDF identity changed')
    fk=module.make_fk(urdf,binding['configuration']['robots'][2]['base_pose'])
    with gzip.open(path/'physical_trace.json.gz','rt') as f:frames={r['step']:r for r in json.load(f)}
    record=records[0];stem=f'decision-{record["index"]:06d}'
    row=json.loads((path/'decisions'/(stem+'.json')).read_text())
    issued=json.loads((path/'decisions'/(stem+'-request.json')).read_text());obs=issued['observation']
    if set(obs)!={'instruction','goal_xy_m','sim_step','sim_time','physics_dt','contact','previous_result'}:
        raise ValueError('Private geometry leaked into saved model metadata')
    with np.load(path/'decisions'/(stem+'.npz'),allow_pickle=False) as arrays:
        if set(arrays.files)!={'head_camera','left_camera','right_camera','third_camera','state','control_target','ee'}:
            raise ValueError('Unexpected model arrays')
        obs=dict(obs,ee=arrays['ee'].tolist(),state=arrays['state'].tolist())
    proof=check_local_top_record(record,templates[0],row,obs,frames[row['observation_step']],fk)
    return dict(passed=True,requests=[proof],private_geometry_excluded_from_model_observations=True)
