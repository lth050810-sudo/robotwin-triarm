"""Explicit model input projection shared by offline and online execution."""
import numpy as np
CAMERAS=('head_camera','left_camera','right_camera','third_camera')
STATES=('FREE','CLOSING','HELD','RELEASING','RELEASED','LOST','INVALID','UNKNOWN')
LOW_DIM=103

def low_dimension(rotation_representation='quaternion'):
    if rotation_representation not in ('quaternion','matrix6d'):raise ValueError('Unsupported rotation representation')
    return LOW_DIM+(6 if rotation_representation=='matrix6d' else 0)

def quaternion_to_rotation6d(value):
    q=np.asarray(value,dtype=np.float64)
    if q.shape[-1:]!=(4,) or not np.isfinite(q).all():raise ValueError('Invalid wxyz quaternion')
    norm=np.linalg.norm(q,axis=-1,keepdims=True)
    if np.any(norm<1e-12) or not np.isfinite(norm).all():raise ValueError('Zero/invalid quaternion norm')
    w,x,y,z=np.moveaxis(q/norm,-1,0)
    # First rotation-matrix column, then second; invariant to q -> -q.
    return np.stack([1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w),
                     2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)],axis=-1)

def encode_observation(obs,include_time=False,rotation_representation='quaternion'):
    dimension=low_dimension(rotation_representation)
    result={}
    for key in CAMERAS:
        a=np.asarray(obs['images'][key])
        if a.dtype!=np.uint8 or a.shape!=(240,320,3):raise ValueError('Missing/malformed RGB')
        result[key]=np.moveaxis(a,-1,0).astype(np.float32)/255.
    parts=[]
    for key,shape in [('state',(24,)),('control_target',(24,)),('ee',(3,7)),('goal_xy_m',(2,))]:
        a=np.asarray(obs[key],dtype=np.float32)
        if a.shape!=shape or not np.isfinite(a).all():raise ValueError('Invalid '+key)
        if key=='ee' and rotation_representation=='matrix6d':
            a=np.concatenate([a[:,:3],quaternion_to_rotation6d(a[:,3:])],axis=-1)
        parts.extend(a.ravel())
    contact=obs['contact']
    for i in range(3):
        state=contact['states'][f'arm_{i}'];one=np.zeros(8)
        one[STATES.index(state) if state in STATES else 7]=1;parts.extend(one)
    parts.extend(float(contact['gripper_targets'][f'arm_{i}']) for i in range(3))
    parts.append(float(contact.get('pending') is not None))
    previous=obs.get('previous_result') or {};reason=previous.get('reason') or {}
    parts.extend([float(previous.get('accepted') is True),float(previous.get('safety_abort') is True),float(reason.get('gap_m',0.)),float(previous.get('executed_steps') or 0)])
    if include_time:parts.append(float(obs['sim_time']))
    result['low']=np.asarray(parts,dtype=np.float32)
    if result['low'].shape!=(dimension+int(include_time),) or not np.isfinite(result['low']).all():raise ValueError('Invalid public feedback')
    return result
