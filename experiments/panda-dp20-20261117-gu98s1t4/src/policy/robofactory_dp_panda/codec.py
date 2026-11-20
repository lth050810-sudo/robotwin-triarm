"""Request labels and decoding; optional public-state move declaration adapter.

Default decoding uses predicted membership. The explicit observed_holding
variant corrects move membership only; neither mode selects expert actions.
"""
import importlib.util
from pathlib import Path
import numpy as np

KINDS=('move_qpos','move_ee','begin_close','continue_close','hold','continue_hold','begin_release','continue_release')
_path=Path(__file__).resolve().parents[2]/'envs/task_support/stack_blocks_triarm/policy_protocol.py'
_spec=importlib.util.spec_from_file_location('_panda_dp_wire_protocol',_path)
_wire=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_wire)

def _validate(payload):
    if type(payload) is not dict or set(payload)&(_wire.HEADER-{'kind'}):
        raise ValueError('Model payload cannot carry transport headers')
    packet=dict(payload,protocol=_wire.PROTOCOL,embodiment=_wire.EMBODIMENT,
                arm_joint_dims=[7,7,7],episode_generation='codec-validation',sequence=0)
    _wire.parse_packet(packet,generation='codec-validation',sequence=0)
    if payload['kind']=='move' and payload['action_type']=='ee':
        q=np.asarray(payload['action']).reshape(3,8)[:,3:7]
        if np.any(np.linalg.norm(q,axis=1)<1e-12):
            raise ValueError('Zero quaternion')

def encode_payload(payload,public_obs=None):
    _validate(payload)
    move=payload['kind']=='move'
    kind=KINDS.index('move_'+payload['action_type'] if move else payload['requests'][0]['op'])
    continuous=np.zeros(48,dtype=np.float64)
    valid=np.zeros(48,dtype=bool)
    members=np.zeros(3,dtype=bool);support=np.zeros(3,dtype=bool)
    copy_pose=np.zeros(3,dtype=bool);copy_grip=np.zeros(3,dtype=bool)
    if move:
        start=24*kind
        continuous[start:start+24]=payload['action'];valid[start:start+24]=True
        if public_obs is not None:
            target=np.asarray(payload['action']).reshape(3,8)
            current=np.asarray(public_obs['control_target']).reshape(3,8)[:,:7] if kind==0 else np.asarray(public_obs['ee'])
            for i in range(3):
                copy_pose[i]=np.max(np.abs(target[i,:7]-current[i]))<=1e-10
                copy_grip[i]=abs(target[i,7]-public_obs['contact']['gripper_targets'][f'arm_{i}'])<=1e-10
                if copy_pose[i]:valid[start+i*8:start+i*8+7]=False
                if copy_grip[i]:valid[start+i*8+7]=False
    for entry in payload['holding'] if move else payload['requests']:
        arm=int(entry['arm'][-1]);members[arm]=True;support[arm]='support' in entry
    return dict(kind=kind,continuous=continuous,continuous_valid=valid,
                members=members,support=support,copy_pose=copy_pose,copy_grip=copy_grip,duration=0 if move else payload['duration_steps'])

def decode_payload(prediction, public_obs, *, observed_holding=False):
    k=prediction['kind']
    if isinstance(k,np.integer): k=int(k)
    if type(k) is not int or not 0<=k<len(KINDS): raise ValueError('Invalid kind')
    members=np.asarray(prediction['members']);support=np.asarray(prediction['support'])
    if members.shape!=(3,) or support.shape!=(3,) or not np.isin(members,[0,1]).all() or not np.isin(support,[0,1]).all():
        raise ValueError('Invalid membership/support mask')
    if observed_holding and k<2:
        # Explicit adapter variant: a move's holding declaration is uniquely
        # fixed by public state. This does NOT choose a contact operation,
        # change a target, invent a support lease, or complete pending work.
        contact=public_obs.get('contact') or {};states=contact.get('states') or {}
        if contact.get('pending') is not None:raise ValueError('Pending contact must be finished by the policy')
        if any(states.get(f'arm_{i}') not in ('FREE','HELD','RELEASED') for i in range(3)):
            raise ValueError('Move requires known, non-transitional public contact states')
        members=np.asarray([states[f'arm_{i}']=='HELD' for i in range(3)])
    if np.any(support.astype(bool)&~members.astype(bool)): raise ValueError('Support on inactive member')
    entries=[]
    for i in range(3):
        if not members[i]:continue
        item=dict(arm=f'arm_{i}',object=f'block_{i}')
        if k>=2:item['op']=KINDS[k]
        if support[i]:item['support']='table' if i==0 else f'block_{i-1}'
        entries.append(item)
    if k<2:
        a=np.asarray(prediction['continuous'],dtype=float)
        if a.shape!=(48,) or not np.isfinite(a).all():raise ValueError('Invalid continuous target')
        action=a[24*k:24*k+24].copy()
        for field in ('copy_pose','copy_grip'):
            bits=np.asarray(prediction.get(field,[False]*3))
            if bits.shape!=(3,) or not np.isin(bits,[0,1]).all():raise ValueError('Invalid reuse mask')
            for i,enabled in enumerate(bits):
                if not enabled:continue
                if field=='copy_pose':
                    value=np.asarray(public_obs['control_target']).reshape(3,8)[i,:7] if k==0 else np.asarray(public_obs['ee'])[i]
                    action[i*8:i*8+7]=value
                else:action[i*8+7]=public_obs['contact']['gripper_targets'][f'arm_{i}']
        if k==1:
            q=action.reshape(3,8)[:,3:7];norm=np.linalg.norm(q,axis=1,keepdims=True)
            if np.any(norm<1e-12):raise ValueError('Zero quaternion')
            # Preserve already-unit teacher requests bit-for-bit. Re-normalizing
            # them can change IK results despite representing the same rotation.
            nonunit=np.abs(norm[:,0]-1.)>1e-12
            q[nonunit]/=norm[nonunit]
        result=dict(kind='move',action_type=('qpos','ee')[k],action=action.tolist(),holding=entries)
    else:
        duration=prediction['duration']
        if isinstance(duration,np.integer):duration=int(duration)
        result=dict(kind='contact',duration_steps=duration,requests=entries)
    _validate(result)
    return result
