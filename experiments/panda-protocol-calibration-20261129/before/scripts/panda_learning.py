"""Model-independent Panda decision boundary. No expert, stage or reference access."""
from copy import deepcopy
from pathlib import Path
import hashlib,json,math
import numpy as np
from envs.task_support.stack_blocks_triarm.policy_protocol import parse_packet,HEADER

CAMERAS=('head_camera','left_camera','right_camera','third_camera')
def _plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:_plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [_plain(v) for v in x]
    return x
def _save(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(_plain(value),f,indent=2,allow_nan=False)
def _vector(value,n):
    a=np.asarray(value,dtype=float)
    if a.shape!=(n,) or not np.isfinite(a).all():raise ValueError('Missing/nonfinite measured vector')
    return a.tolist()


def _clock(step,time,dt):
    import struct
    if (type(step) is not int or step<0 or type(time) not in (int,float)
            or not math.isfinite(time) or time<0 or type(dt) not in (int,float)
            or not math.isfinite(dt) or dt not in (.004,struct.unpack('f',struct.pack('f',.004))[0])):
        raise ValueError('Invalid/noncalibrated decision clock')

def _capability(cap):
    from envs.task_support.stack_blocks_triarm.policy_protocol import PROTOCOL,EMBODIMENT,JOINT_DIMS
    keys=('protocol','embodiment','arm_joint_dims','episode_generation','next_sequence')
    if (type(cap) is not dict or any(k not in cap for k in keys)
            or cap['protocol']!=PROTOCOL or cap['embodiment']!=EMBODIMENT
            or cap['arm_joint_dims']!=JOINT_DIMS or any(type(v) is not int for v in cap['arm_joint_dims'])
            or type(cap['episode_generation']) is not str or not cap['episode_generation']
            or type(cap['next_sequence']) is not int or cap['next_sequence']<0):
        raise ValueError('Invalid live capability')
    return {k:deepcopy(cap[k]) for k in keys}

def model_reason(reason):
    """Only declared semantic feedback; geometry/hashes stay in the audit record."""
    if reason is None:return None
    prefix='Release needs client approach: gap_m='
    if isinstance(reason,str) and reason.startswith(prefix):
        try:
            gap=float(reason[len(prefix):])
            if math.isfinite(gap) and .0003<gap<=.003:
                return dict(code='release_approach_required',gap_m=gap)
        except ValueError:pass
    # Do not recursively expose a full engineering result or arbitrary free text.
    return dict(code='request_rejected')

def observation(raw,instruction,capability,feedback):
    """Allowlisted causal model input; metadata/ground-truth objects are excluded."""
    try:
        r=raw['recording']
        _clock(r['sim_step'],r['sim_time'],r['physics_dt'])
        _capability(capability)
        if r['schema_version']!=2 or type(r['sim_step']) is not int or r['sim_step']<0 or not math.isfinite(r['sim_time']):
            raise ValueError('Missing measured timing')
        if not isinstance(instruction,str) or not instruction:raise ValueError('Instruction required')
        state=_vector(raw['joint_state']['vector'],24)
        target=_vector(raw['control_target']['vector'],24)
        ee=[_vector(raw['ee_state'][s+'_endpose'],7) for s in ('left','right','arm_2')]
        images={}
        for k in CAMERAS:
            if 'rgb' not in raw['observation'].get(k,{}):continue
            a=np.asarray(raw['observation'][k]['rgb'])
            if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<=0:
                raise ValueError('Invalid RGB')
            images[k]=a.copy()
        if not images:raise ValueError('No RGB observations')
        # Only documented public executor feedback; never task stages or object poses.
        cap={k:deepcopy(capability.get(k)) for k in ('states','gripper_targets','pending','release_adjustment')}
        prev=None if feedback is None else {k:deepcopy(feedback.get(k)) for k in ('accepted','executed_steps','sim_step','sim_time','safety_abort','reason')}
        if prev is not None:prev['reason']=model_reason(feedback.get('reason'))
        return dict(images=images,state=state,control_target=target,ee=ee,instruction=instruction,
                    sim_step=r['sim_step'],sim_time=r['sim_time'],physics_dt=r['physics_dt'],
                    contact=cap,previous_result=prev)
    except (KeyError,TypeError) as error:raise ValueError('Missing public observation fields') from error

def packet(payload,capability):
    """Adds transport identity only. Model/teacher must choose every action field."""
    if type(payload) is not dict or set(payload)&(HEADER-{'kind'}):
        raise ValueError('Payload must not supply session headers')
    try:
        header={k:deepcopy(capability[k]) for k in ('protocol','embodiment','arm_joint_dims','episode_generation')}
        header['sequence']=capability['next_sequence']
        result=dict(deepcopy(payload),**header)
        return parse_packet(result,generation=header['episode_generation'],sequence=header['sequence'])
    except (KeyError,TypeError) as error:raise ValueError('Missing live capability') from error

class DecisionSession:
    """Causal public-boundary recorder; does not select model/teacher actions."""
    def __init__(self,task,output,*,instruction,label_source,provenance):
        if label_source not in ('human_teacher','scripted_teacher','model','interface_probe'):
            raise ValueError('Declare decision origin')
        self.task=task;self.root=Path(output);self.root.mkdir(parents=True,exist_ok=False)
        self.instruction=instruction;self.origin=label_source;self.index=0;self.pending=None;self.rows=[];self.closed=False
        cap=_capability(task.get_policy_contact_info())
        self.generation=cap['episode_generation'];self.initial_capability=cap
        self.initial_step=task._sim_step;self.initial_time=task._sim_time
        _save(self.root/'session.json',dict(format='panda_decisions_v2',label_source=label_source,
            instruction=instruction,provenance=provenance,episode_generation=self.generation,
            initial_capability=cap,initial_step=self.initial_step,initial_time=self.initial_time,
            layout=getattr(task,'layout_metadata',None),scope='public_request_labels_not_expert_trace_conversion'))
    def observe(self):
        if self.closed:raise ValueError('Session closed')
        cap=self.task.get_policy_contact_info();identity=_capability(cap)
        if identity['episode_generation']!=self.generation:raise ValueError('Reset requires new session')
        expected=self.initial_capability if not self.rows else self.rows[-1]['capability_after']
        step=self.initial_step if not self.rows else self.rows[-1]['end_step']
        time=self.initial_time if not self.rows else self.rows[-1]['end_time']
        if identity!=expected or self.task._sim_step!=step or abs(self.task._sim_time-time)>1e-9:
            raise ValueError('Unrecorded action/physics; start a new session')
        value=observation(self.task.get_obs(),self.instruction,cap,self.task.last_action_result)
        if hasattr(self.task,'STACK_XY'):value['goal_xy_m']=_vector(self.task.STACK_XY,2)
        self.pending=(deepcopy(value),deepcopy(cap))
        return value
    def step(self,payload):
        if self.closed or self.pending is None:raise ValueError('Fresh observation required')
        obs,cap=self.pending;before=_capability(cap);live=_capability(self.task.get_policy_contact_info())
        if live!=before or self.task._sim_step!=obs['sim_step'] or abs(self.task._sim_time-obs['sim_time'])>1e-9:
            raise ValueError('Stale observation/reset; no action issued')
        self.pending=None;request=packet(payload,cap)
        stem='decision-'+str(self.index).zfill(6)
        arrays=dict(obs['images']);arrays.update(state=np.asarray(obs['state']),control_target=np.asarray(obs['control_target']),ee=np.asarray(obs['ee']))
        with (self.root/(stem+'.npz')).open('xb') as f:np.savez_compressed(f,**arrays)
        meta={k:v for k,v in obs.items() if k not in ('images','state','control_target','ee')}
        _save(self.root/(stem+'-request.json'),dict(request=request,observation=meta,observation_file=stem+'.npz',capability_before=before))
        accepted=False;error=None;previous_feedback=self.task.last_action_result
        try:accepted=bool(self.task.take_action(request))
        except Exception as exc:error=repr(exc);raise
        finally:
            # Early terminal return may leave the previous request's feedback untouched.
            fresh=self.task.last_action_result is not previous_feedback
            feedback=deepcopy(self.task.last_action_result) if fresh else None
            cap_error=None
            try:after=_capability(self.task.get_policy_contact_info())
            except Exception as exc:after=None;cap_error=repr(exc)
            positive=(accepted and fresh and isinstance(feedback,dict) and feedback.get('accepted') is True
                      and not feedback.get('safety_abort') and error is None and after is not None)
            row=dict(index=self.index,payload=deepcopy(payload),request=request,
                capability_before=before,capability_after=after,capability_error=cap_error,returned_accepted=accepted,
                observation_step=obs['sim_step'],observation_time=obs['sim_time'],
                end_step=self.task._sim_step,end_time=self.task._sim_time,
                feedback=feedback,error=error,positive_label=positive,
                observation_file=stem+'.npz',request_file=stem+'-request.json')
            _save(self.root/(stem+'.json'),row);self.rows.append(row);self.index+=1
        return accepted
    def finish(self):
        if self.closed:raise ValueError('Session closed')
        self.closed=True;self.pending=None
        complete=bool(self.task.policy_check_success() and not getattr(self.task,'safety_abort',False))
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(self.root.iterdir()) if p.is_file()}
        candidate=(complete and any(r['positive_label'] for r in self.rows)
            and self.origin in ('human_teacher','scripted_teacher') and self.initial_capability['next_sequence']==0
            and all(r['error'] is None and r['capability_error'] is None and not (r['feedback'] or {}).get('safety_abort') for r in self.rows))
        result=dict(format='panda_decisions_v2',completed=complete,decisions=len(self.rows),
                    positive_labels=sum(r['positive_label'] for r in self.rows),label_source=self.origin,
                    full_task_bc_candidate=candidate,artifacts=files)
        _save(self.root/'manifest.json',result)
        return result

def validate_decisions(directory,*,require_full=False):
    """Verify transport/time causality; old v1 remains readable for audit only."""
    root=Path(directory);manifest=json.loads((root/'manifest.json').read_text())
    session=json.loads((root/'session.json').read_text())
    if manifest.get('format')!=session.get('format') or manifest.get('format') not in ('panda_decisions_v1','panda_decisions_v2'):
        raise ValueError('Not an actual decision recording; HDF5/drive traces are not policy labels')
    if 'session.json' not in manifest['artifacts']:raise ValueError('Unbound session identity')
    for name,sha in manifest['artifacts'].items():
        if Path(name).name!=name or hashlib.sha256((root/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('Changed/missing decision artifact')
    if manifest['format']=='panda_decisions_v1':
        if require_full:raise ValueError('Legacy decision recording lacks independent causal capability evidence')
        return dict(passed=False,legacy_audit_readable=True,full_task_bc_candidate=False,
                    blockers=['missing_causal_capability_metadata'],model_performance_verified=False)
    expected=_capability(session['initial_capability'])
    previous_step=session['initial_step'];previous_time=session['initial_time'];dt=None
    positives=0;clean=True
    if type(manifest['decisions']) is not int or manifest['decisions']<1:raise ValueError('No decision evidence')
    for i in range(manifest['decisions']):
        stem='decision-'+str(i).zfill(6);required=[stem+'.json',stem+'.npz',stem+'-request.json']
        if not all(n in manifest['artifacts'] for n in required):raise ValueError('Unbound decision files')
        row=json.loads((root/required[0]).read_text());issued=json.loads((root/required[2]).read_text())
        req=row['request'];obs=issued['observation'];before=_capability(row['capability_before']);after=_capability(row['capability_after'])
        if before!=expected or before!=issued['capability_before']:raise ValueError('Request capability chain mismatch')
        if before['episode_generation']!=session['episode_generation']:raise ValueError('Mixed session generation')
        parse_packet(req,generation=before['episode_generation'],sequence=before['next_sequence'])
        if {k:v for k,v in after.items() if k!='next_sequence'}!={k:v for k,v in before.items() if k!='next_sequence'}:
            raise ValueError('Capability identity changed')
        if req!=issued['request'] or {k:v for k,v in req.items() if k not in HEADER-{'kind'}}!=row['payload']:
            raise ValueError('Label differs from actual issued request')
        _clock(obs['sim_step'],obs['sim_time'],obs['physics_dt'])
        _clock(row['observation_step'],row['observation_time'],obs['physics_dt'])
        _clock(row['end_step'],row['end_time'],obs['physics_dt'])
        if dt is None:dt=obs['physics_dt']
        if dt!=obs['physics_dt']:raise ValueError('Mixed physical timestep')
        _clock(previous_step,previous_time,dt)
        if (row['index']!=i or row['observation_step']!=obs['sim_step'] or row['observation_time']!=obs['sim_time']
                or row['end_step']<row['observation_step'] or row['observation_step']!=previous_step
                or abs(row['observation_time']-previous_time)>1e-9):
            raise ValueError('Decision/observation causal alignment mismatch')
        delta=row['end_step']-row['observation_step'];consumed=after['next_sequence']-before['next_sequence']
        returned=row['returned_accepted']
        if type(returned) is not bool or consumed not in (0,1) or (consumed==0 and (returned or delta)):
            raise ValueError('Wrong request sequence consumption')
        if returned and delta<=0:raise ValueError('Accepted request did not execute')
        if abs(row['end_time']-row['observation_time']-delta*dt)>1e-7:
            raise ValueError('Decision physical clock mismatch')
        fb=row['feedback']
        positive=(returned and isinstance(fb,dict) and fb.get('accepted') is True and not fb.get('safety_abort')
                  and row['error'] is None and row['capability_error'] is None)
        if positive!=row['positive_label']:raise ValueError('Rejected action mislabeled positive')
        if isinstance(fb,dict):
            _clock(fb.get('sim_step'),fb.get('sim_time'),dt)
            if (fb.get('executed_steps')!=delta or fb['sim_step']!=row['end_step']
                    or abs(fb['sim_time']-row['end_time'])>1e-9):
                raise ValueError('Feedback/physical interval mismatch')
        elif fb is not None:raise ValueError('Invalid feedback')
        with np.load(root/required[1],allow_pickle=False) as arrays:
            _vector(arrays['state'],24);_vector(arrays['control_target'],24)
            if arrays['ee'].shape!=(3,7) or not np.isfinite(arrays['ee']).all():raise ValueError('Invalid measured EE')
            cameras=set(arrays.files)&set(CAMERAS)
            if not cameras:raise ValueError('No bound RGB')
            for k in cameras:
                if arrays[k].ndim!=3 or arrays[k].shape[-1]!=3 or arrays[k].dtype!=np.uint8:raise ValueError('Invalid bound RGB')
        clean=clean and row['error'] is None and row['capability_error'] is None and not (fb or {}).get('safety_abort')
        positives+=positive;previous_step=row['end_step'];previous_time=row['end_time'];expected=after
    if positives!=manifest['positive_labels'] or manifest['label_source']!=session['label_source']:
        raise ValueError('Decision count/origin mismatch')
    candidate=(manifest['completed'] is True and positives>0 and session['label_source'] in ('human_teacher','scripted_teacher')
               and session['initial_capability']['next_sequence']==0 and clean)
    if candidate!=manifest['full_task_bc_candidate']:raise ValueError('Candidate status mismatch')
    if require_full and not candidate:raise ValueError('No complete teacher policy-request demonstration')
    return dict(passed=True,decisions=manifest['decisions'],positive_labels=positives,
                full_task_bc_candidate=candidate,model_performance_verified=False)

def inspect_expert_hdf(path):
    """Report actual semantics; deliberately does not synthesize policy labels."""
    import h5py
    with h5py.File(path,'r') as f:
        result=dict(recording_schema_version=int(f.attrs.get('recording_schema_version',1)),
            measured_state=f['state'].attrs.get('semantics')=='measured',
            joint_action_semantics=f['action'].attrs.get('joint_semantics'),
            layout=json.loads(f.attrs.get('layout_metadata','null')),
            timing_available='timing' in f,full_policy_labels_available=False,
            blockers=['No recorded public decision requests with causal pre-decision images',
                      'Expert contact/secure-hold/release intent is not equivalent to sampled drive targets'])
    return result

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('path');p.add_argument('--require-full',action='store_true')
    a=p.parse_args();path=Path(a.path)
    result=validate_decisions(path,require_full=a.require_full) if path.is_dir() else inspect_expert_hdf(path)
    print(json.dumps(result,indent=2))
    if a.require_full and not result.get('full_task_bc_candidate'):return 1
    return 0
if __name__=='__main__':raise SystemExit(main())
