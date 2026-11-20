"""Explicit policy operations for the registered fixed-layout stack task.

No expert preparation/motion function is called here. Numeric moves keep the
existing planner; contact packets advance only the explicitly requested ticks.
"""
import copy
import uuid
import numpy as np
from .factory_sync import FactoryBatchController
from .policy_protocol import parse_packet, PROTOCOL, SIDES, EMBODIMENT, JOINT_DIMS
from .staged_cube import contact_jaws
from .closing_curve import three_stage_targets
from .cube_geometry import panda_opening_ready
from envs.robot.triarm_contact import _matrix
from .release_budget import ReleaseBudget


def validate_pad_projection(world, direction, gap, cube, half, *, max_travel):
    """Intersect the finite physical closing ray with the actual target OBB.

    A support-plane gap is not a center-ray intersection distance. It stays
    exclusively in the calibrated closure-curve calculation below.
    """
    world=np.asarray(world,dtype=float);direction=np.asarray(direction,dtype=float)
    cube=np.asarray(cube,dtype=float);half=np.asarray(half,dtype=float)
    if (world.shape!=(3,) or direction.shape!=(3,) or cube.shape!=(4,4) or half.shape!=(3,)
            or not np.isfinite(np.r_[world,direction,cube.ravel(),half,gap,max_travel]).all()
            or np.any(half<=0) or gap<0 or max_travel<=0
            or abs(np.linalg.norm(direction)-1.)>1e-6
            or np.dot(direction,cube[:3,3]-world)<=0):
        raise ValueError('Invalid or backward pad closing ray')
    origin=cube[:3,:3].T@(world-cube[:3,3]);delta=cube[:3,:3].T@direction
    enter,leave=0.,float(max_travel)
    for axis in range(3):
        if abs(delta[axis])<=1e-12:
            if abs(origin[axis])>half[axis]:
                raise ValueError('Pad closing ray misses target cube')
            continue
        times=((-half[axis]-origin[axis])/delta[axis],(half[axis]-origin[axis])/delta[axis])
        enter=max(enter,min(times));leave=min(leave,max(times))
        if enter>leave+1e-12:
            raise ValueError('Pad closing ray misses target cube within joint travel')
    return enter


class PolicyContactController(FactoryBatchController):
    def __init__(self, task, profile):
        super().__init__(task, profile)
        self.episode_generation=uuid.uuid4().hex
        self.sequence=0
        self.closed=False
        self.pending=None
        self._policy_scope=None
        self._policy_control=None
        self.audit=[]
        self.release_adjustment=None
        self._failed_release=None

    def invalidate(self):
        self.closed=True;self.pending=None;self._policy_scope=None;self._policy_control=None
        self.release_adjustment=None;self._failed_release=None
        self.book.fault("Policy session closed")

    def fault(self,reason):
        self.release_adjustment=None;self._failed_release=None
        super().fault(reason)

    def _prepare_release_move(self,packet):
        adjustment=getattr(self,'release_adjustment',None)
        if adjustment is None:return
        if adjustment['releasing']:raise ValueError('Release is already in progress')
        e=adjustment['entry'];budget=adjustment['budget'];robot=self.task.robot
        if packet['action_type']=='ee':
            for i,side in enumerate(SIDES):
                if i==e['index']:continue
                actual=np.asarray(getattr(robot,'get_'+side+'_ee_pose')(),dtype=float)
                goal=np.array(packet['action'][8*i:8*i+7],dtype=float)
                norm=np.linalg.norm(goal[3:])
                if norm<1e-8:raise ValueError('Invalid companion hold rotation')
                goal[3:]/=norm
                rotation=min(np.linalg.norm(goal[3:]-actual[3:]),np.linalg.norm(goal[3:]+actual[3:]))
                if not np.allclose(goal[:3],actual[:3],atol=1e-7,rtol=0) or rotation>1e-7:
                    raise ValueError('Release adjustment must hold other arms at measured poses')
            pose=getattr(robot,'get_'+e['side']+'_ee_pose')()
            budget.begin(packet['action'][8*e['index']:8*e['index']+7],pose,step=self.task._sim_step)
        else:
            # Settling must retain the actual applied targets on every arm.
            # It cannot hide another correction inside joint-space packets.
            budget.before_step(self.task._sim_step,self.task.scene.get_timestep())
            for i,side in enumerate(SIDES):
                targets=[float(j.get_drive_target()[0]) for j in getattr(robot,side+'_arm_joints')]
                if not np.allclose(packet['action'][8*i:8*i+7],targets,atol=1e-7,rtol=0):
                    raise ValueError('Release settling must hold applied joint targets')

    def _check_release_step(self):
        adjustment=getattr(self,'release_adjustment',None)
        if adjustment is not None and not adjustment['releasing']:
            adjustment['budget'].before_step(self.task._sim_step,self.task.scene.get_timestep())

    def _check_release_control_length(self,control):
        adjustment=getattr(self,'release_adjustment',None)
        if adjustment is None or adjustment['releasing']:return
        count=max([len(v['position']) if k.endswith('_arm') else v['num_step']
                   for k,v in control.items()]+[0])
        if count:
            adjustment['budget'].before_step(self.task._sim_step+count-1,self.task.scene.get_timestep())

    def capture_contact_frames(self):
        self._check_release_step()
        super().capture_contact_frames()

    def _release_adjustment_info(self):
        adjustment=getattr(self,'release_adjustment',None)
        if adjustment is None:return None
        b=adjustment['budget']
        return dict(arm=adjustment['entry']['arm'],reference_pose=b.reference.tolist(),
                    target_pose=b.target.tolist(),attempts=b.attempts,releasing=adjustment['releasing'],
                    start_step=b.start,attempt_start_step=b.attempt_start,
                    current_ee_poses={key:list(map(float,getattr(self.task.robot,'get_'+side+'_ee_pose')()))
                        for key,side in zip(('left','right','arm_2'),SIDES)})

    def info(self):
        if self.closed:return None
        states={e['arm']: (self.book.record(e['entity']).state
                if self.book.record(e['entity']) is not None else 'FREE') for e in self.entries.values()}
        targets={e['arm']:float(self.task.robot.get_gripper_target(e['arm'])) for e in self.entries.values()}
        return dict(protocol=PROTOCOL,embodiment=EMBODIMENT,arm_joint_dims=list(JOINT_DIMS),episode_generation=self.episode_generation,next_sequence=self.sequence,
                    states=states,gripper_targets=targets,
                    release_adjustment=self._release_adjustment_info(),
                    completion=getattr(self.task,'policy_completion_feedback',lambda:None)(),
                    pending=None if self.pending is None else {k:self.pending[k] for k in ('kind','cursor','budget','arms')})

    def _entries(self, requests):
        return [self._entry(getattr(self.task,r['object']),r['arm']) for r in requests]

    def validate_continuation(self, packet):
        ticket=self.pending
        if ticket is None:
            raise ValueError('No pending contact operation')
        if (any(r['op']!='continue_'+ticket['kind'] for r in packet['requests'])
                or sorted(r['arm'] for r in packet['requests'])!=ticket['arms']
                or self.task._sim_step-ticket['start']!=ticket['cursor']
                or packet['duration_steps']>ticket['budget']-ticket['cursor']):
            raise ValueError('Contact membership, clock or remaining budget mismatch')
        self._entries(packet['requests'])
        return ticket

    def prepare_move(self, packet):
        if self.pending is not None:
            raise ValueError('Finish pending contact operation before moving')
        active=self.active_entries()
        if {e['arm'] for e in active}!={r['arm'] for r in packet['holding']}:
            raise ValueError('Move must identify every held object')
        dim=7  # Three Panda joint and EE layouts both use seven values plus grip.
        for request,e in zip(packet['holding'],self._entries(packet['holding'])):
            if self.book.record(e['entity']).state!='HELD':
                raise ValueError('Moving requires verified HELD state')
            goal=packet['action'][e['index']*(dim+1)+dim]
            if abs(goal-self.task.robot.get_gripper_target(e['arm']))>1e-7:
                raise ValueError('Held gripper target cannot change during move')
            if 'support' in request:
                # Exact support identity already validated by parser. This only
                # installs a lease; every shadow and real contact is still checked.
                e['support']=self._support(e,'placement')
        self._prepare_release_move(packet)

    def _check_support(self,e,support):
        # A positive native separation with zero impulse is proximity, not a
        # physical pickup push. Keep near-envelope checks but grant no support
        # collision authority until actual contact exists. Placement and the
        # legacy expert path retain their calibrated evidence rules.
        return super()._check_support(e,support,actual_contact_required=support.kind=='pickup')

    def _screen_closure(self,e):
        if self.book.record(e['entity']) is not None:
            raise ValueError('Arm/object already occupied')
        q=np.asarray(e['art'].get_qpos())[e['jaw_indices']]
        v=np.asarray(e['art'].get_qvel())[e['jaw_indices']]
        targets=np.array([j.get_drive_target()[0] for j,_,_ in e['joints']])
        if not np.isfinite(np.r_[q,v,targets]).all() or np.ptp(targets)>1e-8 or np.max(np.abs(v))>.001:
            raise ValueError('Jaws must be stationary at a symmetric opening')
        if not panda_opening_ready(q,v,targets):
            raise ValueError('Panda jaws require measured 40mm opening')
        contacts,evidence=contact_jaws(self,e)
        scale=getattr(self.task.robot,e['side']+'_gripper_scale')
        cube=_matrix(e['actor']);half=(self.task.LOCAL_MAX-self.task.LOCAL_MIN)/2
        for index,finger in enumerate(e['fingers']):
            pad=self.profile['pads'][e['index']][index]
            if 'triangles' in pad:
                triangles=np.asarray(pad['triangles'])
                weights=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
                point=np.average(triangles.mean(1),axis=0,weights=weights)
            else:
                point=(np.asarray(pad['lower'])+pad['upper'])/2;point[pad['axis']]=pad['surface']
            frame=_matrix(finger.entity)
            world=frame[:3,:3]@point+frame[:3,3]
            joint=e['joints'][index][0]
            direction=-joint.get_global_pose().to_transformation_matrix()[:3,0]
            travel=float(q[index]-max(0.,scale[0],joint.get_limits()[0][0]))
            validate_pad_projection(world,direction,evidence[index]['gap_m'],cube,half,max_travel=travel)
        support=self._support(e,'pickup')
        actual,allowed,force=self._check_support(e,support)
        if not actual or not allowed or force<=.05:
            raise ValueError('Pickup lacks current registered loaded support')
        scale=getattr(self.task.robot,e['side']+'_gripper_scale')
        curve=three_stage_targets(float(targets[0]),contacts,scale)
        return dict(entry=e,stream=(curve-scale[0])/(scale[1]-scale[0]),support=support)

    def prepare_contact(self, packet):
        if self.pending is not None:return self.validate_continuation(packet)
        requests=packet['requests'];op=requests[0]['op']
        if op.startswith('continue_'):raise ValueError('No operation to continue')
        entries=self._entries(requests);items=[]
        kind={'begin_close':'close','begin_release':'release','hold':'hold'}[op]
        budget=200 if kind=='hold' else 300
        if packet['duration_steps']>budget:raise ValueError('Requested ticks exceed operation budget')
        for e in entries:
            if kind=='close':items.append(self._screen_closure(e));continue
            record=self.book.record(e['entity'])
            if record is None or record.state!='HELD':raise ValueError('Operation requires actual HELD state')
            scale=getattr(self.task.robot,e['side']+'_gripper_scale')
            if kind=='release':
                adjustment=getattr(self,'release_adjustment',None)
                if adjustment is not None and adjustment['entry'] is not e:
                    raise ValueError('Finish the active release adjustment first')
                e['support']=self._support(e,'placement')
                self._check_support(e,e['support'])
                gap=float(self._corners(e)[:,2].min())-e['support'].height
                if not -.001<=gap<=.0003 or not self.release_geometry(e):
                    if .0003<gap<=.003:
                        self._failed_release=e
                    raise ValueError('Release needs client approach: gap_m='+str(gap))
                start=self.task.robot.get_gripper_target(e['arm'])
                stream=np.r_[np.linspace(start,1.,200),np.ones(100)]
                self._validate_release_control(e,{e['side']+'_gripper':dict(result=stream,num_step=300,per_step=(1-start)/200)})
            else:
                if (e['support'].kind!='pickup' or e.get('cube_transport_hold')
                        or float(self._corners(e)[:,2].min())<=e['support'].height+e['support'].depth_limit):
                    raise ValueError('Secure hold requires a newly airborne pickup')
                q=np.asarray(e['art'].get_qpos())[e['jaw_indices']]
                targets=np.array([j.get_drive_target()[0] for j,_,_ in e['joints']])
                final=float(q.mean()-.002)
                if (not np.isfinite(np.r_[q,targets]).all() or np.ptp(q)>.001 or np.ptp(targets)>1e-8
                        or not max(0.,scale[0])<final<targets[0]<q.min()):
                    raise ValueError('Secure hold has no calibrated compression range')
                n=int(np.ceil((targets[0]-final)/(.003*.004)))+1
                if n>budget:raise ValueError('Secure hold exceeds original 200 ticks')
                stream=(np.r_[np.linspace(targets[0],final,n),np.repeat(final,budget-n)]-scale[0])/(scale[1]-scale[0])
            items.append(dict(entry=e,stream=stream))
        return dict(kind=kind,items=items,arms=sorted(e['arm'] for e in entries),cursor=0,budget=budget,
                    start=self.task._sim_step)

    def commit_contact(self,ticket):
        if ticket is self.pending:return
        for item in ticket['items']:
            e=item['entry'];kind=ticket['kind']
            if kind=='close':
                token=self.book.issue(e['entity'],e['arm'],scene=self.task.scene,episode=self.task.ep_num)
                record=self.book.begin(token,actor=e['entity'],arm=e['arm'],scene=self.task.scene,
                                       episode=self.task.ep_num,step=self.task._sim_step)
                e.update(record=record,initial=_matrix(e['actor']),relative=None,previous_relative=None,
                         unilateral_since=None,lost_since=None,support=item['support'],last_step=self.task._sim_step,
                         expected_drive_force=1.,holding_pending=False,cube_transport_hold=False)
                e['saved_drives']=[(j,j.get_stiffness(),j.get_damping(),j.get_force_limit(),j.get_drive_mode()) for j,_,_ in e['joints']]
                for j,_,_ in e['joints']:j.set_drive_property(1000.,64.,force_limit=1.,mode='force')
            elif kind=='release':
                self.book.release(e['entity'])
                if getattr(self,'release_adjustment',None) is not None:
                    self.release_adjustment['releasing']=True
            else:
                self._set_holding_force(e);e['cube_transport_hold']=True
            self.events.append(dict(event='policy_'+kind,arm=e['arm'],step=self.task._sim_step))
        self.pending=ticket

    def next_control(self,ticket):
        result={}
        for item in ticket['items']:
            e=item['entry'];r=self.book.record(e['entity'])
            value=(self.task.robot.get_gripper_target(e['arm'])
                   if ticket['kind']=='close' and r is not None and r.state=='HELD'
                   else float(item['stream'][ticket['cursor']]))
            result[e['side']+'_gripper']=dict(result=[value],num_step=1,per_step=0.)
        return result

    def finish_contact(self,ticket):
        if ticket['cursor']!=ticket['budget']:return
        for item in ticket['items']:
            e=item['entry'];r=self.book.record(e['entity'])
            if ticket['kind']=='close':self.book.finish_close(e['entity'])
            elif ticket['kind']=='release':
                if r is not None:raise ValueError('Release budget ended without verified FREE')
                self.release_adjustment=None
                if e['index']==0 and self.foundation is None:self.seal_foundation()
                if e['index']==1 and self.middle is None:self.seal_middle()
            elif r is None or r.state!='HELD':raise ValueError('Secure hold lost grasp')
        self.pending=None

    def validate_controls(self,control,policy):
        if not policy or self._policy_scope not in ('move','contact'):
            raise ValueError('Missing internal policy execution scope')
        if control is not self._policy_control:
            raise ValueError('Unsealed policy control identity')
        self._check_release_control_length(control)
        if self._policy_scope=='contact':
            if any(not key.endswith('_gripper') for key in control):
                raise ValueError('Contact packet cannot move arms')
            return
        for e in self.active_entries():
            if self.book.record(e['entity']).state!='HELD':raise ValueError('Move requires HELD')
            values=np.asarray(control[e['side']+'_gripper']['result'])
            if not np.allclose(values,self.task.robot.get_gripper_target(e['arm']),atol=1e-7,rtol=0):
                raise ValueError('Held gripper changed during movement')

    def _snapshot(self):
        adjustment=getattr(self,'release_adjustment',None)
        return dict(release_adjustment=None if adjustment is None else dict(
                        entry=adjustment['entry'],budget=copy.deepcopy(adjustment['budget']),releasing=adjustment['releasing']),
                    entries={key:dict(e) for key,e in self.entries.items()},
                    supports=[(e['support'],dict(e['support'].__dict__)) for e in self.entries.values() if e.get('support') is not None],
                    records=dict(self.book._records),record_fields=[(r,dict(r.__dict__)) for r in self.book._records.values()],
                    tokens=dict(self.book._tokens),generation=self.book.generation,
                    flags={k:getattr(self,k) for k in ('foundation','middle','stack_registered','top_registered')},
                    drives=[(j,j.get_stiffness(),j.get_damping(),j.get_force_limit(),j.get_drive_mode())
                            for e in self.entries.values() for j,_,_ in e['joints']],pending=self.pending)

    def _rollback(self,snapshot):
        issued=getattr(self,'release_adjustment',None)
        previous=snapshot['release_adjustment']
        # A validated correction already sent to planning consumes an attempt,
        # even if planning fails before physics. Rolling back permissions must
        # not replenish the physical adjustment budget.
        keep_issued=(issued is not None and previous is not None and
                     issued['budget'].attempts>previous['budget'].attempts)
        self.release_adjustment=issued if keep_issued else previous
        for key,values in snapshot['entries'].items():self.entries[key].clear();self.entries[key].update(values)
        for support,values in snapshot['supports']:support.__dict__.clear();support.__dict__.update(values)
        self.book._records=snapshot['records'];self.book._tokens=snapshot['tokens'];self.book.generation=snapshot['generation']
        for record,values in snapshot['record_fields']:record.__dict__.clear();record.__dict__.update(values)
        for key,value in snapshot['flags'].items():setattr(self,key,value)
        for j,k,d,f,mode in snapshot['drives']:
            if (j.get_stiffness(),j.get_damping(),j.get_force_limit(),j.get_drive_mode())!=(k,d,f,mode):
                j.set_drive_property(k,d,force_limit=f,mode=mode)
        self.pending=snapshot['pending']
        if self.book.failure is not None:
            self.release_adjustment=None
            self.book.fault(self.book.failure)

    def apply_packet(self,packet):
        if self.closed:return False
        task=self.task;start=task._sim_step;snapshot=None;parsed=None
        attempt_start=task.take_action_cnt
        if self._policy_scope is not None:raise ValueError('Nested policy call')
        if (task.safety_abort or task.eval_success or
                (task.step_lim is not None and task.take_action_cnt>=task.step_lim)):
            return False
        # Execution evidence belongs to this request, including zero-step rejects.
        task.last_action_result=None
        self._failed_release=None
        try:
            parsed=parse_packet(packet,generation=self.episode_generation,sequence=self.sequence)
            self.sequence+=1;snapshot=self._snapshot()
            self._policy_scope=parsed['kind']
            if parsed['kind']=='move':
                self.prepare_move(parsed)
                accepted=task._take_triarm_action(parsed['action'],parsed['action_type'])
            else:
                ticket=self.prepare_contact(parsed);self.commit_contact(ticket);task.take_action_cnt+=1
                accepted=True
                for _ in range(parsed['duration_steps']):
                    before=task._sim_step
                    try:
                        accepted=task._take_checked_triarm_controls(self.next_control(ticket),save_freq=None,policy=True)
                    finally:ticket['cursor']+=task._sim_step-before
                    if not accepted or task.eval_success:break
                if accepted and not task.eval_success:self.finish_contact(ticket)
            if not accepted and task._sim_step==start:self._rollback(snapshot)
            reason=None if accepted else copy.deepcopy(getattr(task,'last_action_result',None))
        except Exception as error:
            accepted=False;reason=str(error)
            if task._sim_step==start and snapshot is not None:self._rollback(snapshot)
            elif task._sim_step>start:
                task._get_execution_guard().abort('policy_contact',dict(accepted=False,reason='POLICY_CONTACT_FAILED',detail=str(error)))
        finally:
            self._policy_scope=None;self._policy_control=None
            if task.take_action_cnt==attempt_start:task.take_action_cnt+=1
        # This state intentionally survives a zero-step physical release
        # rejection. Other rejected commands roll back tentative counters.
        if self._failed_release is not None and not task.safety_abort:
            e=self._failed_release
            if getattr(self,'release_adjustment',None) is None:
                self.release_adjustment=dict(entry=e,releasing=False,budget=ReleaseBudget(
                    getattr(task.robot,'get_'+e['side']+'_ee_pose')(),step=task._sim_step,dt=task.scene.get_timestep()))
            else:self.release_adjustment['budget'].retry()
        self._failed_release=None
        if accepted and not task.safety_abort and getattr(task,'policy_check_success',lambda:False)():
            task.eval_success=True
        previous=copy.deepcopy(getattr(task,'last_action_result',None))
        if isinstance(previous,dict) and 'policy_contact' in previous:
            previous=previous.get('execution')
        result=dict(success=bool(accepted),accepted=bool(accepted),executed_steps=task._sim_step-start,
                    sim_step=task._sim_step,sim_time=task._sim_time,policy_contact=self.info(),
                    safety_abort=task.safety_abort,reason=reason,execution=previous)
        # Keep the executor's first stop reason at the top level too.
        if task.safety_abort and isinstance(previous,dict):
            result['reason']=previous.get('reason',reason)
            for key in ('stage','detail','contexts'):
                if key in previous:result[key]=previous[key]
        task.last_action_result=result
        self.audit.append(dict(request=copy.deepcopy(packet),feedback=copy.deepcopy(result)))
        return bool(accepted)
