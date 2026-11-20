"""Independent acceptance of the existing schema-2 export, without rewriting it."""
import hashlib,pickle
from pathlib import Path
import cv2,h5py,numpy as np

def _require(condition,message):
    if not condition:raise ValueError(message)

def validate_episode(path,expected_arms,*,expected_joint_dims=None):
    arms=tuple(expected_arms)
    _require(arms in (('left','right'),('left','right','arm_2')),'Unsupported arm order')
    with h5py.File(path,'r') as f:
        _require(f.attrs.get('recording_schema_version')==2,'New collection requires recording schema 2')
        _require(bool(f.attrs.get('measured_state_available')) and bool(f.attrs.get('timing_available')),'Missing state/timing declaration')
        for group in ('state','action','next_state','timing','vision'):_require(group in f,'Missing '+group)
        _require(f['state'].attrs.get('semantics')=='measured','State must be measured')
        _require(f['action'].attrs.get('joint_semantics')=='next_sampled_drive_target','Action must be next sampled applied target')
        times={}
        for key in ('state_time','action_time','state_sim_step','action_sim_step','dt'):
            _require(key in f['timing'],'Missing timing '+key);v=np.asarray(f['timing'][key])
            _require(v.ndim==1 and len(v)>0 and np.isfinite(v).all(),'Invalid timing '+key);times[key]=v
        n=len(times['dt']);_require(all(len(v)==n for v in times.values()),'Timing length mismatch')
        for before,after in (('state_time','action_time'),('state_sim_step','action_sim_step')):
            a,b=times[before],times[after]
            _require(np.all(b>a) and np.all(np.diff(a)>0) and np.all(np.diff(b)>0),'Nonadvancing time or steps')
            _require(np.array_equal(a[1:],b[:-1]),'Broken transition adjacency')
        for key in ('state_sim_step','action_sim_step'):_require(np.equal(times[key],np.floor(times[key])).all(),'Noninteger simulation step')
        _require(np.allclose(times['dt'],times['action_time']-times['state_time'],atol=1e-12,rtol=1e-9),'Wrong transition dt')
        dims=expected_joint_dims
        if dims is not None:_require(len(dims)==len(arms) and all(type(v) is int and v>0 for v in dims),'Invalid robot dimensions')
        for arm_index,arm in enumerate(arms):
            joint=arm+'_joint_states' if arm=='arm_2' else arm+'_arm_joint_states'
            _require(joint in f['state'] and f['state'][joint].ndim==2,'Missing joint state')
            joint_dim=dims[arm_index] if dims is not None else f['state'][joint].shape[1]
            _require(joint_dim>0,'Empty joint state')
            for field,width in ((joint,joint_dim),(arm+'_ee_joint_states',1),(arm+'_ee_poses',7)):
                values={}
                for group in ('state','action','next_state'):
                    _require(field in f[group],'Missing '+group+'/'+field);v=np.asarray(f[group][field])
                    _require(v.shape==(n,width) and np.isfinite(v).all(),'Invalid '+group+'/'+field);values[group]=v
                _require(np.array_equal(values['state'][1:],values['next_state'][:-1]),'Next-state pairing mismatch')
                if field.endswith('_ee_poses'):
                    _require(np.array_equal(values['action'],values['next_state']),'Pose alias changed semantics')
        expected=('cam_head','cam_left_wrist','cam_right_wrist')+(('cam_third_wrist',) if len(arms)==3 else ())
        for camera in expected:_require(camera in f['vision'],'Missing camera '+camera)
        shapes={}
        for camera,group in f['vision'].items():
            _require('colors' in group and len(group['colors'])==n,'Camera length mismatch')
            shape=None
            for encoded in group['colors']:
                decoded=cv2.imdecode(np.frombuffer(bytes(encoded),dtype=np.uint8),cv2.IMREAD_COLOR)
                _require(decoded is not None and decoded.ndim==3,'Undecodable RGB frame')
                if shape is None:shape=decoded.shape
                _require(decoded.shape==shape,'Changing camera dimensions')
            shapes[camera]=list(shape)
        return dict(recording_schema_version=2,transitions=n,arms=list(arms),cameras=shapes,
                    start_time=float(times['state_time'][0]),end_time=float(times['action_time'][-1]),
                    min_dt=float(min(times['dt'])),max_dt=float(max(times['dt'])))

def verify_against_cache(path,cache_dir):
    files=sorted(Path(cache_dir).glob('*.pkl'),key=lambda p:int(p.stem))
    _require(len(files)>=2,'Insufficient recorded frames')
    _require([int(p.stem) for p in files]==list(range(len(files))),'Missing or duplicate recorded frame index')
    with h5py.File(path,'r') as f:
        _require(len(f['timing/dt'])==len(files)-1,'Frame/transition count mismatch')
        previous=None
        for index,source in enumerate(files):
            with source.open('rb') as stream:frame=pickle.load(stream)
            if previous is not None:
                i=index-1
                for group,raw,which in (('state','joint_state',previous),('action','control_target',frame),('next_state','joint_state',frame)):
                    for arm,joint,grip in (('left','left_arm','left_gripper'),('right','right_arm','right_gripper'),('arm_2','arm_2','arm_2_gripper')):
                        if joint not in which[raw]:continue
                        for source_key,target_key in ((joint,joint+'_joint_states'),(grip,arm+'_ee_joint_states')):
                            _require(np.array_equal(np.asarray(f[group][target_key][i]),np.asarray(which[raw][source_key],dtype=f[group][target_key].dtype).reshape(-1)),'Raw state/action mismatch '+group+'/'+target_key)
                for group,record in (('state',previous),('next_state',frame)):
                    for arm in ('left','right','arm_2'):
                        source_key=arm+'_endpose';target_key=arm+'_ee_poses'
                        if target_key not in f[group]:continue
                        expected=np.asarray(record['ee_state'][source_key],dtype=f[group][target_key].dtype)
                        _require(np.array_equal(f[group][target_key][i],expected),'Raw end-effector pose mismatch')
                for camera,target in (('head_camera','cam_head'),('left_camera','cam_left_wrist'),('right_camera','cam_right_wrist'),('third_camera','cam_third_wrist'),('front_camera','cam_third_view'),('global_camera','cam_global')):
                    if camera not in previous['observation'] or 'rgb' not in previous['observation'][camera]:continue
                    ok,encoded=cv2.imencode('.jpg',np.asarray(previous['observation'][camera]['rgb']))
                    _require(ok and target in f['vision'] and bytes(f['vision'][target]['colors'][i])==encoded.tobytes(),'Raw RGB frame/time mismatch '+camera)
                for name,record in (('state',previous),('action',frame)):
                    _require(f['timing/'+name+'_sim_step'][i]==record['recording']['sim_step'],'Raw step mismatch')
                    _require(f['timing/'+name+'_time'][i]==record['recording']['sim_time'],'Raw time mismatch')
            previous=frame
    return dict(raw_frames=len(files),transitions_compared=len(files)-1,matched=True)
