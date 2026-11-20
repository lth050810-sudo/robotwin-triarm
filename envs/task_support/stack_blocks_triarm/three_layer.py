"""Isolated three-arm stack; original executor and contact limits remain active."""
import numpy as np
import transforms3d as t3d
from sapien.physx import PhysxRigidDynamicComponent
from envs.utils import ArmTag,transforms
from envs.robot.triarm_contact import _entity,_matrix
from envs.robot.triarm_contact_contract import SupportLease
from .two_layer import StackController,bearing,slow_transport
from .stack_support import corners,angle,inspect_pair,validate_support_witness
from .three_support import StableTower,top_route,leveling_transform,leveling_hover
from .top_setdown import retime_checked_setdown,expert_top_timing

class ThreeLayerController(StackController):
    def _plan_setdown(self,e,target,feedback=False,reference=None,descent=None):
        plan=super()._plan_setdown(e,target,feedback=feedback,reference=reference,descent=descent)
        return self._retime_setdown(e,target,plan,feedback=feedback)

    def _retime_setdown(self,e,target,plan,feedback=False):
        if feedback or self.middle is None or e['support'].surface is not self.middle['entity']:return plan
        self._middle()
        if e['entity'] is not self.task.block_2.actor or self._entry(e['entity'],'arm_2') is not e:
            raise ValueError('Slow top setdown requires exact registered green')
        # Parent records the planning path as before; replay validates that same
        # path and repeats this timing transform. plan_action seals our result.
        factor=1 if expert_top_timing(self.task) else 4
        result=retime_checked_setdown(self.task,e,target,plan,factor=factor)
        self.events.append(dict(step=self.task._sim_step,event='stack_slow_top_setdown',factor=factor,
            original_frames=len(plan['position']),frames=len(result['position']),native_fk_rechecked=True))
        return result
    def _validate_secure_hold(self,e):
        if e['index']!=2:return super()._validate_secure_hold(e)
        self._middle()
        if (e['entity'] is not self.task.block_2.actor or self._entry(e['entity'],'arm_2') is not e
                or e['arm']!='arm_2' or e['side']!='third'):
            raise ValueError('Secure third hold requires the registered green cube')
        record=self.book.record(e['entity'])
        if (record is None or record.state!='HELD' or self.active_action is not None
                or self._holding_command is not None or e['support'].kind!='pickup' or e.get('cube_transport_hold')):
            raise ValueError('Secure third hold requires an idle held pickup')
        if float(self._corners(e)[:,2].min())<=e['support'].height+e['support'].depth_limit:
            raise ValueError('Secure third hold requires actual support clearance')
    def __init__(self,*args):
        super().__init__(*args);self.middle=None;self.top_registered=False;self.top_samples=[]
        self._slow_approach_pending=False
    def prepare_action(self,action):
        approach=action.args.pop('_stack_cube_approach',False)
        local=action.args.pop('_stack_cube_slow_local',False)
        if approach and local:raise ValueError('Conflicting empty third timing requests')
        slow=2 if approach else 4 if local else None
        result=super().prepare_action(action)
        if slow:
            self._middle()
            if (action.arm_tag.canonical!='arm_2' or action.action!='move' or self.active_action is not None
                    or self.book.record(self.task.block_2.actor) is not None
                    or self._slow_approach_pending):raise ValueError('Invalid empty third approach authority')
            self._slow_approach_pending=slow
        return result
    def _prepare_holding(self,control):
        if not getattr(self,'_slow_approach_pending',False):
            result=super()._prepare_holding(control);action=self.active_action
            if action is not None and action[0]=='placement' and action[1]['index']==2:
                e=action[1];record=self.book.record(e['entity'])
                if (self.middle is None or not self.top_registered or e['support'].surface is not self.middle['entity']
                        or e['entity'] is not self.task.block_2.actor or record is None or record.state!='HELD'
                        or result.get('third_arm') is None
                        or any(v is not None for k,v in result.items() if k!='third_arm')):
                    raise ValueError('Slow top approach requires registered single third placement')
                factor=1 if expert_top_timing(self.task) else 4
                plan=result['third_arm'] if factor==1 else slow_transport(result['third_arm'])
                self.events.append(dict(step=self.task._sim_step,event='stack_slow_top_approach',factor=factor,
                    original_frames=len(result['third_arm']['position']),frames=len(plan['position'])))
                return dict(result,third_arm=plan)
            return result
        factor=self._slow_approach_pending
        self._slow_approach_pending=False
        if (self.active_action is not None or self.book.record(self.task.block_2.actor) is not None
                or control.get('third_arm') is None
                or any(v is not None for k,v in control.items() if k!='third_arm')):
            raise ValueError('Slow approach requires only the free third arm')
        result=super()._prepare_holding(control);plan=slow_transport(result['third_arm'],factor=factor)
        self.events.append(dict(step=self.task._sim_step,event='stack_slow_empty_approach' if factor==2 else 'stack_slow_empty_local',factor=factor,
            original_frames=len(result['third_arm']['position']),frames=len(plan['position'])))
        return dict(result,third_arm=plan)
    def _move_centering(self,e,target):
        if e['index']!=2:return super()._move_centering(e,target)
        if self._entry(e['entity'],'arm_2') is not e or self.book.record(e['entity']) is not None:
            raise ValueError('Invalid empty third centering motion')
        group=self.task.move_to_pose(ArmTag('arm_2'),target)
        group[1][0].args['_stack_cube_slow_local']=True
        return self.task.move(group)
    def fault(self,reason):
        self._slow_approach_pending=False
        return super().fault(reason)
    def _live_proof(self,name,read):
        cache=getattr(self,'_callback_live_proofs',None)
        if cache is None:return read()
        if name not in cache:cache[name]=read()
        return cache[name]
    def _foundation(self):return self._live_proof('foundation',super()._foundation)
    def _released_pair(self):return self._live_proof('middle_load',super()._released_pair)
    def _middle_data(self):
        self._foundation();load=self._released_pair()
        actor=self.task.block_1.actor;m=_matrix(actor);body=actor.find_component_by_type(PhysxRigidDynamicComponent)
        if body is None or m[2,2]<np.cos(.01):raise ValueError('Middle support is not an upright dynamic cube')
        v=np.r_[body.linear_velocity,body.angular_velocity]
        if not np.isfinite(v).all() or np.linalg.norm(v[:3])>.005 or np.linalg.norm(v[3:])>.05:
            self.events.append(dict(step=self.task._sim_step,event='middle_motion_rejected',
                matrix=m.tolist(),linear_velocity=v[:3].tolist(),angular_velocity=v[3:].tolist(),
                top_matrix=_matrix(self.task.block_2).tolist()))
            raise ValueError('Middle support is moving')
        return dict(load,matrix=m,top=float(corners(m)[:,2].max()))
    def seal_middle(self):
        if self.middle is not None:raise ValueError('Middle support already registered')
        data=self._middle_data()
        self.middle=dict(entity=self.task.block_1.actor,reference=data['matrix'].copy(),height=data['top'],
            target=[*data['matrix'][:2,3],data['top']+.025,1.,0.,0.,0.])
        self.events.append(dict(step=self.task._sim_step,event='stack_middle_registered',target=self.middle['target']))
    def _middle(self):
        if self.middle is None:raise ValueError('Middle support unavailable')
        if self.middle['entity'] is not self.task.block_1.actor:raise ValueError('Middle support identity changed')
        if not any(a is self.middle['entity'] for a in self.task.scene.get_all_actors()):raise ValueError('Middle support removed')
        data=self._middle_data();ref=self.middle['reference']
        if np.linalg.norm(data['matrix'][:3,3]-ref[:3,3])>.001 or angle(ref,data['matrix'])>.01:
            raise ValueError('Middle support moved beyond registration')
        return data
    def _top_keys(self):
        from mplib.sapien_utils.conversion import convert_object_name
        return tuple(convert_object_name(_entity(x)) for x in (self.task.block_1,self.task.block_2))
    def _top_is_free(self):return self.book.record(self.task.block_2.actor) is None
    def _support(self,e,kind):
        if kind!='placement' or e['index']!=2:return super()._support(e,kind)
        self._middle()
        if e['entity'] is not self.task.block_2.actor or self._entry(e['entity'],e['arm']) is not e:
            raise ValueError('Unregistered third stack actor')
        support=SupportLease(self.middle['entity'],'placement',height=self.middle['height'],
            center=self.middle['reference'][:2,3],half=(.030,.030),depth_limit=self.profile['depth_m'],
            speed_limit=self.profile['support_speed_m_s'])
        self.top_registered=True;return support
    def _top_evidence(self):
        lower=self.task.block_1.actor;upper=self.task.block_2.actor;m=_matrix(lower);u=_matrix(upper)
        points=self._points(upper,lower,np.eye(4));dt=float(self.task.scene.get_timestep());data=bearing(points,dt)
        geometry=inspect_pair(m,u,contact=data['near'],proximity_only=not data['actual'])
        for p in points:
            if p['separation']<=.001 or np.linalg.norm(p['impulse'])/dt>.001:
                validate_support_witness(m,u,p['local'])
        return dict(data,**geometry)
    def _released_top(self):
        if not self.top_registered or not self._top_is_free():raise ValueError('No released top relation')
        data=self._top_evidence()
        if not data['loaded']:raise ValueError('Released top cube lacks actual support')
        return data
    def _check_support(self,e,support):
        if self.middle is not None and support.surface is self.middle['entity']:
            if e['index']!=2 or e['entity'] is not self.task.block_2.actor or not self.top_registered:
                raise ValueError('Unregistered top support actor')
            self._middle();self._top_evidence()
        return super()._check_support(e,support)
    def extra_pairs(self,objects,pairs):
        pairs=super().extra_pairs(objects,pairs)
        if self.top_registered:
            middle,top=self._top_keys();base,_,_=self._pair_keys();known={frozenset(p) for p in pairs}
            for pair in [(top,middle),(top,base)]:
                if frozenset(pair) not in known:pairs.append(pair)
        return pairs
    def classify_current(self,answer):
        # Only immutable, already-released LOWER supports are shared inside
        # this callback. The active green state machine still runs each time.
        if (self.middle is None or self.book.record(self.task.block_0.actor) is not None
                or self.book.record(self.task.block_1.actor) is not None):
            return self._classify_current_once(answer)
        if getattr(self,'_callback_live_proofs',None) is not None:raise ValueError('Nested live proof scope')
        self._callback_live_proofs={}
        try:return self._classify_current_once(answer)
        finally:self._callback_live_proofs=None
    def _classify_current_once(self,answer):
        result=super().classify_current(answer)
        if self.middle is None:return result
        self._middle()
        if self.top_registered and self._top_is_free():
            data=self._released_top();pair=frozenset(self._top_keys())
            if not self.top_samples or self.top_samples[-1]['step']!=self.task._sim_step:
                self.top_samples.append(dict(step=self.task._sim_step,**data))
            result=dict(result,collisions=[p for p in result['collisions'] if frozenset(p)!=pair])
        return result
    def classify_shadow(self,context,objects,answer):
        # Only deduplicate read-only live evidence INSIDE this synchronous
        # callback. No proof survives to another sample, step, or exception.
        # Predicted geometry is still checked on every sample below.
        if getattr(self,'_callback_live_proofs',None) is not None:raise ValueError('Nested shadow proof scope')
        self._callback_live_proofs={}
        try:return self._classify_shadow_once(context,objects,answer)
        finally:self._callback_live_proofs=None
    def _classify_shadow_once(self,context,objects,answer):
        if self.middle is not None:
            self._middle();middle,top=self._top_keys();pair=frozenset((middle,top))
            if self.top_registered and any(frozenset(p)==pair for p in answer['collisions']):
                inspect_pair(objects[middle].pose.to_transformation_matrix(),objects[top].pose.to_transformation_matrix(),contact=True)
        result=super().classify_shadow(context,objects,answer)
        if self.middle is not None and self.top_registered and self._top_is_free():
            self._released_top();pair=frozenset(self._top_keys())
            result=dict(result,collisions=[p for p in result['collisions'] if frozenset(p)!=pair])
        return result

