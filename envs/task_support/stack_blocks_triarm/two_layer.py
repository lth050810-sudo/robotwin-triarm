"""Isolated two-layer cube expert. Public controller/executor remain unchanged."""
import sys
from pathlib import Path
import numpy as np
from .staged_cube import StagedController
from envs.robot.triarm_contact import _entity,_matrix
from envs.robot.triarm_contact_contract import SupportLease
from envs.utils import ArmTag
from sapien.physx import PhysxRigidDynamicComponent
from .stack_support import corners,angle,inspect_pair,StableStack,validate_support_witness
from .gc_policy import CycleCollection

def slow_transport(plan,factor=4):
    if type(factor) is not int or factor not in (2,4):raise ValueError('Uncalibrated transport timing factor')
    q=np.asarray(plan['position'],dtype=float)
    count=factor*(len(q)-1)+1
    if q.ndim!=2 or len(q)<3 or not np.isfinite(q).all() or count>2500:
        raise ValueError('Invalid or overlong cube transport path')
    grid=np.linspace(0,len(q)-1,count)
    position=np.stack([np.interp(grid,np.arange(len(q)),q[:,i]) for i in range(q.shape[1])],axis=1)
    velocity=np.gradient(position,.004,axis=0);velocity[[0,-1]]=0.
    return dict(plan,position=position,velocity=velocity)

def bearing(points,dt):
    if not np.isfinite(dt) or abs(dt-.004)>1e-9:raise ValueError('Invalid support timestep')
    force=0.;actual=False;near=False
    for p in points:
        n=np.asarray(p['normal']);impulse=np.asarray(p['impulse']);separation=float(p['separation'])
        if (n.shape!=(3,) or impulse.shape!=(3,) or not np.isfinite(np.r_[n,impulse,separation]).all()
                or abs(np.linalg.norm(n)-1)>.001):raise ValueError('Invalid support contact evidence')
        f=float(np.linalg.norm(impulse)/dt);force+=f
        if separation<-.001:raise ValueError('Support depth exceeds1mm')
        if separation<=.001 or f>.001:
            near=True
            if n[2]<.9:raise ValueError('Support contact is not upward')
        actual=bool(actual or separation<=0 or f>.001)
    if force>10:raise ValueError('Support force exceeds10N')
    return dict(actual=actual,near=near,force_N=force,loaded=bool(actual and force>.05))

class StackController(StagedController):
    def __init__(self,*args):
        super().__init__(*args);self.foundation=None;self.stack_registered=False;self.stack_samples=[];self._secure_entry=None;self._stack_feedback=None
    def _approach_support(self,e):
        if e['index']!=1 or self.foundation is None or e['support'].surface is not self.foundation['entity']:
            return super()._approach_support(e)
        if self._stack_feedback is not None:raise ValueError('Nested stack feedback')
        self._stack_feedback=(e,self.task._sim_step)
        try:return super()._approach_support(e)
        finally:self._stack_feedback=None
    def retime_stack_feedback(self,control):
        scope=getattr(self,'_stack_feedback',None)
        if scope is None:return control
        e,start=scope;record=self.book.record(e['entity'])
        if (self._entry(e['entity'],'arm_1') is not e or record is None or record.state!='HELD'
                or e['support'].surface is not self.foundation['entity'] or control.get('right_arm') is None
                or any(v is not None for k,v in control.items() if k!='right_arm')):
            raise ValueError('Invalid registered stack feedback authority')
        plan=slow_transport(control['right_arm']);frames=len(plan['position'])
        if frames>250:raise ValueError('Stack feedback exceeds original 250-frame bound')
        if (self.task._sim_step-start+frames)*.004>6.+1e-12:
            raise ValueError('Stack feedback exceeds original six-second budget')
        self.events.append(dict(step=self.task._sim_step,event='stack_slow_feedback',frames=frames,
            original_frames=len(control['right_arm']['position']),factor=4))
        return dict(control,right_arm=plan)
    def _validate_secure_hold(self,e):
        if self._entry(e['entity'],e['arm']) is not e:raise ValueError('Unregistered secure-hold entry')
        record=self.book.record(e['entity'])
        if (e['index']!=1 or record is None or record.state!='HELD' or self.active_action is not None
                or self._holding_command is not None or e['support'].kind!='pickup' or e.get('cube_transport_hold')):
            raise ValueError('Secure hold requires the explicitly held right cube')
        if float(self._corners(e)[:,2].min())<=e['support'].height+e['support'].depth_limit:
            raise ValueError('Secure hold requires actual support clearance')
    def request_secure_hold(self,e):
        self._validate_secure_hold(e)
        if self._secure_entry is not None:raise ValueError('Secure hold already pending')
        self._secure_entry=e
    def _prepare_holding(self,control):
        e=getattr(self,'_secure_entry',None)
        if e is not None:
            self._secure_entry=None;self._validate_secure_hold(e);arm=e['side']+'_arm';key=e['side']+'_gripper'
            if control.get(arm) is None or any(v is not None for k,v in control.items() if k!=arm):
                raise ValueError('Secure hold requires a single explicit arm hold')
            q=np.asarray(e['art'].get_qpos())[e['jaw_indices']]
            targets=np.array([j.get_drive_target()[0] for j,_,_ in e['joints']]);scale=getattr(self.task.robot,e['side']+'_gripper_scale')
            final=float(q.mean()-.002)
            if (q.shape!=(2,) or not np.isfinite(np.r_[q,targets]).all() or abs(q[0]-q[1])>.001
                    or abs(targets[0]-targets[1])>1e-8 or not max(0.,scale[0])<final<targets[0]<q.min()):
                raise ValueError('Invalid original secure-hold compression target')
            frames=int(np.ceil((targets[0]-final)/(.003*.004)))+1
            if frames>len(control[arm]['position']):raise ValueError('Insufficient secure-hold frames')
            values=np.linspace(targets[0],final,frames)
            command=dict(result=((values-scale[0])/(scale[1]-scale[0])).tolist(),num_step=frames,per_step=0.)
            self._set_holding_force(e);e['holding_pending']=False;e['cube_transport_hold']=True
            self._holding_command=(key,command);self.active_action=('holding',e)
            self.events.append(dict(step=self.task._sim_step,event='stack_secure_hold',arm=e['arm'],frames=frames,
                start_m=float(targets[0]),end_m=final,drive_force_N=e.get('expected_drive_force')))
            return dict(control,**{key:command})
        result=super()._prepare_holding(control)
        # Explicit expert descent needs the same bounded slow timing as the
        # preceding transport. Policy moves have no expert action scope here.
        if self.active_action is not None and self.active_action[0] in ('placement','descent'):
            e=self.active_action[1];key=e['side']+'_arm'
            if e['index'] in (0,1) and result.get(key) is not None:
                original=result[key];result=dict(result);result[key]=slow_transport(original)
                self.events.append(dict(step=self.task._sim_step,event='stack_slow_transport',arm=e['arm'],
                    action_kind=self.active_action[0],original_frames=len(original['position']),frames=len(result[key]['position']),factor=4))
        return result
    def _pair_keys(self):
        from mplib.sapien_utils.conversion import convert_object_name
        return tuple(convert_object_name(_entity(x)) for x in (self.task.block_0,self.task.table,self.task.block_1))
    def _upper_is_free(self):return self.book.record(self.task.block_1.actor) is None
    def _base_evidence(self):
        t=self.task;base=t.block_0.actor;m=_matrix(base);body=base.find_component_by_type(PhysxRigidDynamicComponent)
        if self.book.record(base) is not None:raise ValueError('Foundation is still held')
        if m[2,2]<np.cos(.01):raise ValueError('Foundation is not upright')
        if np.linalg.norm(m[:2,3]-np.array(t.STACK_XY))>.003:raise ValueError('Foundation outside stack target')
        bottom=float(corners(m)[:,2].min());height=.740+t.table_z_bias
        if abs(bottom-height)>.001:raise ValueError('Foundation not on table')
        if np.linalg.norm(body.linear_velocity)>.005 or np.linalg.norm(body.angular_velocity)>.05:
            self.events.append(dict(step=t._sim_step,event='foundation_motion_rejected',base=m.tolist(),
                linear_velocity=np.asarray(body.linear_velocity).tolist(),angular_velocity=np.asarray(body.angular_velocity).tolist(),
                upper=_matrix(t.block_1.actor).tolist(),
                support_points=[{k:np.asarray(v).tolist() for k,v in p.items()}
                    for p in self._points(t.block_1.actor,base,np.eye(4))]))
            raise ValueError('Foundation is moving')
        evidence=bearing(self._points(base,_entity(t.table),np.eye(4)),float(t.scene.get_timestep()))
        if not evidence['loaded']:raise ValueError('Foundation lacks actual table load')
        return dict(evidence,matrix=m,top=float(corners(m)[:,2].max()))
    def seal_foundation(self):
        if self.foundation is not None:raise ValueError('Foundation already registered')
        data=self._base_evidence()
        self.foundation=dict(entity=self.task.block_0.actor,reference=data['matrix'].copy(),height=data['top'],
                             target=[*data['matrix'][:2,3],data['top']+.025,1.,0.,0.,0.])
        self.events.append(dict(step=self.task._sim_step,event='stack_foundation_registered',target=self.foundation['target']))
    def _foundation(self):
        if self.foundation is None:raise ValueError('Foundation unavailable')
        if self.foundation['entity'] is not self.task.block_0.actor:raise ValueError('Foundation identity changed')
        if not any(a is self.foundation['entity'] for a in self.task.scene.get_all_actors()):raise ValueError('Foundation removed')
        data=self._base_evidence();ref=self.foundation['reference']
        if np.linalg.norm(data['matrix'][:3,3]-ref[:3,3])>.001 or angle(ref,data['matrix'])>.01:
            raise ValueError('Foundation moved beyond fixed support registration')
        return data
    def _support(self,e,kind):
        if kind!='placement' or e['index']!=1:return super()._support(e,kind)
        self._foundation()
        support=SupportLease(self.foundation['entity'],'placement',height=self.foundation['height'],
            center=self.foundation['reference'][:2,3],half=(.030,.030),depth_limit=self.profile['depth_m'],
            speed_limit=self.profile['support_speed_m_s'])
        # Region bounds are only a broad envelope. Exact bottom-face overlap,
        # <=3mm centering and real top-face contacts are checked separately.
        self.stack_registered=True
        return support
    def _face_evidence(self):
        base=self.task.block_0.actor;upper=self.task.block_1.actor
        m=_matrix(base);u=_matrix(upper);points=self._points(upper,base,np.eye(4));dt=float(self.task.scene.get_timestep())
        data=bearing(points,dt)
        geometry=inspect_pair(m,u,contact=data['near'],proximity_only=not data['actual'])
        for p in points:
            if p['separation']<=.001 or np.linalg.norm(p['impulse'])/dt>.001:
                try:validate_support_witness(m,u,p['local'])
                except ValueError:
                    self.events.append(dict(step=self.task._sim_step,event='stack_face_rejected',
                        base=m.tolist(),upper=u.tolist(),
                        points=[{k:np.asarray(v).tolist() for k,v in point.items()} for point in points]))
                    raise
        return dict(data,**geometry)
    def _released_pair(self):
        if not self.stack_registered or not self._upper_is_free():raise ValueError('No released stack relation')
        data=self._face_evidence()
        if not data['loaded']:raise ValueError('Released upper cube lacks actual support')
        return data
    def _check_support(self,e,support):
        if self.foundation is not None and support.surface is self.foundation['entity']:
            if e['index']!=1 or not self.stack_registered:raise ValueError('Unregistered stack support actor')
            self._foundation();self._face_evidence()
        return super()._check_support(e,support)
    def extra_pairs(self,objects,pairs):
        pairs=super().extra_pairs(objects,pairs)
        if self.foundation is not None:
            base,table,upper=self._pair_keys();known={frozenset(p) for p in pairs}
            for pair in [(base,table),(upper,base)]:
                if frozenset(pair) not in known:pairs.append(pair)
        return pairs
    def classify_current(self,answer):
        data=None
        if self.foundation is not None:data=self._foundation()
        result=super().classify_current(answer)
        if data is None:return result
        base,table,upper=self._pair_keys();allowed={frozenset((base,table))}
        if self.stack_registered and self._upper_is_free():
            sample=self._released_pair();allowed.add(frozenset((upper,base)))
            if not self.stack_samples or self.stack_samples[-1]['step']!=self.task._sim_step:
                self.stack_samples.append(dict(step=self.task._sim_step,**sample))
        return dict(result,collisions=[p for p in result['collisions'] if frozenset(p) not in allowed])
    def classify_shadow(self,context,objects,answer):
        if self.foundation is None:return super().classify_shadow(context,objects,answer)
        self._foundation();base,table,upper=self._pair_keys();pair=frozenset((upper,base))
        hit=any(frozenset(p)==pair for p in answer['collisions'])
        if self.stack_registered and hit:
            inspect_pair(objects[base].pose.to_transformation_matrix(),objects[upper].pose.to_transformation_matrix(),contact=True)
        result=super().classify_shadow(context,objects,answer);allowed={frozenset((base,table))}
        if self.stack_registered and self._upper_is_free():
            self._released_pair();allowed.add(pair)
        return dict(result,collisions=[p for p in result['collisions'] if frozenset(p) not in allowed])

