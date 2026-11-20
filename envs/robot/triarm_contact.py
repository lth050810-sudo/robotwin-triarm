"""Explicit expert grasp contacts for registered tri-arm wooden blocks.

No policy message, actor name, proximity inference or gripper scalar creates
authority. Callers without a controller retain the existing collision rules.
The controller monitors sampled physics; it does not certify continuous contact.
"""
import copy
import json
import math
import hashlib
from pathlib import Path
import numpy as np
from .triarm_contact_contract import ContactBook, SupportLease
from .triarm_contact_geometry import check_pad, moved_copy

SIDES=('left','right','third')


def _entity(value):return getattr(value,'actor',value)
def _matrix(value):return np.asarray(_entity(value).pose.to_transformation_matrix(),dtype=float)


def _local_plan_digest(plan):
    if type(plan) is not dict or set(plan)!={'status','position','velocity'} or plan['status']!='Success':
        raise ValueError('Local plan has unexpected execution fields or status')
    position=np.asarray(plan['position'],dtype='<f8');velocity=np.asarray(plan['velocity'],dtype='<f8')
    if position.ndim!=2 or not position.size or velocity.shape!=position.shape or not np.isfinite(position).all() or not np.isfinite(velocity).all():
        raise ValueError('Local plan has invalid trajectory content')
    header=json.dumps(['Success',list(position.shape)],separators=(',',':')).encode('ascii')
    return hashlib.sha256(header+position.tobytes(order='C')+velocity.tobytes(order='C')).hexdigest()


class ContactController:
    CALIBRATED_PADS_SHA256='ca624d338ca865684df766a7f7b014eb2a8d1c9eb079c5d706a6d1fec4014734'
    MAX_OPERATION_SECONDS=30.
    MAX_CLOSING_JAW_SPEED_M_S=.04
    @classmethod
    def validate_model_profile(cls,profile):
        if (profile.get('version')!='panda-contact-v1'
                or profile.get('embodiment')!='franka_panda_triarm'):
            raise ValueError('Controlled contacts require the Panda model profile')
        try:
            pads=json.dumps(profile['pads'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        except (KeyError,TypeError,ValueError) as error:
            raise ValueError('Invalid Panda pad data') from error
        if hashlib.sha256(pads).hexdigest()!=cls.CALIBRATED_PADS_SHA256:
            raise ValueError('Panda pad geometry or asset identity changed')

    def __init__(self,task,profile):
        from mplib.sapien_utils.conversion import convert_object_name
        if task.robot_mode!='tri_arm':
            raise ValueError('Unsupported controlled-contact profile')
        self.validate_model_profile(profile)
        expected_physics={'enable_pcm':False,'enable_tgs':True}
        if (profile.get('scene_physics')!=expected_physics or
                any(type(profile['scene_physics'][k]) is not bool for k in expected_physics)):raise ValueError('Uncalibrated contact scene profile')
        actual_physics=task.scene.physx_system.get_config()
        if any(bool(getattr(actual_physics,k)) is not v for k,v in expected_physics.items()):
            raise ValueError('Actual contact scene physics differs from calibrated profile')
        numeric=('stiffness','damping','drive_force_N','target_speed_m_s','force_N','depth_m',
                 'closing_displacement_m','hold_seconds','release_seconds','unilateral_seconds',
                 'lost_contact_seconds','slip_m','turn_rad','step_slip_m','step_turn_rad','support_speed_m_s')
        if any(type(profile[k]) not in (int,float) or not math.isfinite(profile[k]) or profile[k]<=0 for k in numeric):
            raise ValueError('Invalid contact profile values')
        if (profile['stiffness']!=1000 or profile['damping']!=64 or profile['drive_force_N']!=1
                or profile['target_speed_m_s']>.03 or profile['force_N']>10 or profile['depth_m']>.001
                or profile['hold_seconds']<.08 or profile['release_seconds']<.04):
            raise ValueError('Profile exceeds the independently tested operating envelope')
        maxima={'closing_displacement_m':.01,'unilateral_seconds':.4,'lost_contact_seconds':.02,
                'slip_m':.003,'turn_rad':.05,'step_slip_m':.0002,'step_turn_rad':.002,'support_speed_m_s':.1}
        if any(profile[k]>limit for k,limit in maxima.items()):
            raise ValueError('Profile exceeds calibrated contact monitoring limits')
        try:
            pads=json.dumps(profile['pads'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        except (KeyError,TypeError,ValueError) as error:
            raise ValueError('Invalid calibrated pad data') from error
        if hashlib.sha256(pads).hexdigest()!=self.CALIBRATED_PADS_SHA256:
            raise ValueError('Pad geometry or asset identity differs from bound Panda data')
        dt=float(task.scene.get_timestep())
        if not math.isfinite(dt) or abs(dt-.004)>1e-9:raise ValueError('Uncalibrated contact timestep')
        holding=profile.get('holding_drive_force_N',profile['drive_force_N'])
        if type(holding) not in (int,float) or not math.isfinite(holding) or not 0<holding<=3:
            raise ValueError('Invalid bounded holding drive force')
        if 'third_closing' in profile:raise ValueError('Retired mixed-robot closing schedule')
        self.holding_drive_force=holding
        self.task=task;self.profile=copy.deepcopy(profile);self.entries={};self.operations={}
        self.active_action=None;self.events=[];self.last_evidence=[];self.history=[];self.last_sample=None
        self._native_contact_frames=None;self._native_contact_step=None
        self._holding_command=None
        self._descent_targets={};self._prepared_descents=set();self._local_descent_plans={};self._resolved_descent_poses={}
        bindings=[]
        for i,side in enumerate(SIDES):
            actor=getattr(task,'block_'+str(i));entity=actor.actor;art=getattr(task.robot,side+'_entity')
            joints=list(getattr(task.robot,side+'_gripper'));fingers=[j.child_link for j,_,_ in joints]
            if len(fingers)!=2 or any(m!=1 or o!=0 for _,m,o in joints):
                raise ValueError('Unsupported calibrated gripper mapping')
            if any(abs(f.mass-1)>1e-6 for f in fingers):raise ValueError('Calibrated finger mass changed')
            for finger in fingers:
                for shape in finger.collision_shapes:
                    material=shape.physical_material
                    actual=(material.static_friction,material.dynamic_friction,material.restitution,shape.contact_offset,shape.rest_offset)
                    if not np.allclose(actual,(.3,.3,.1,.01,0),atol=1e-6,rtol=0):
                        raise ValueError('Calibrated finger material/contact offsets changed')
            if ([j.get_name() for j,_,_ in joints]!=['panda_finger_joint1','panda_finger_joint2']
                    or len(getattr(task.robot,side+'_arm_joints'))!=7):
                raise ValueError('Contact binding is not the seven-joint Panda gripper')
            asset_dir=Path(getattr(task.robot,side+'_urdf_path')).resolve().parent
            path=asset_dir/'franka_description/meshes/collision/finger.stl'
            fingerprint=hashlib.sha256(path.read_bytes()).hexdigest()
            if any(fingerprint!=pad['mesh_sha256'] for pad in profile['pads'][i]):
                raise ValueError('Panda collision asset changed')
            if joints[0][0].parent_link is not joints[1][0].parent_link:
                raise ValueError('Gripper needs a common rigid anchor')
            key=convert_object_name(entity);artkey=convert_object_name(art)
            entry=dict(actor=actor,entity=entity,arm='arm_'+str(i),side=side,index=i,
                       key=key,joints=joints,fingers=fingers,art=art,
                       jaw_indices=[list(art.get_active_joints()).index(j) for j,_,_ in joints],
                       anchor=joints[0][0].parent_link,
                       anchor_key=artkey+'/'+joints[0][0].parent_link.name,
                       finger_keys=[artkey+'/'+f.name for f in fingers],record=None)
            self.entries[id(entity)]=entry;bindings.append((entity,entry['arm']))
        self.book=ContactBook(task.scene,task.ep_num,profile['version'],bindings,
                              hold_seconds=profile['hold_seconds'],release_seconds=profile['release_seconds'])

    def _entry(self,actor,arm=None):
        entity=_entity(actor);entry=self.entries.get(id(entity))
        if entry is None or entry['entity'] is not entity or (arm is not None and entry['arm']!=arm):
            raise ValueError('Unregistered contact actor/arm')
        if not any(a is entity for a in self.task.scene.get_all_actors()):raise ValueError('Contact target removed from scene')
        self.book._context(self.task.scene,self.task.ep_num)
        return entry

    def issue_grasp(self,actor,arm):
        e=self._entry(actor,arm)
        token=self.book.issue(e['entity'],arm,scene=self.task.scene,episode=self.task.ep_num)
        deadline=self.task._sim_step+math.ceil(self.MAX_OPERATION_SECONDS/float(self.task.scene.get_timestep()))
        operation=object();self.operations[operation]=('closing',e,token,deadline)
        return operation

    def issue_place(self,actor,arm,target):
        e,r,target=self._placement_record(actor,arm,target)
        place=object();release=object()
        deadline=self.task._sim_step+math.ceil(self.MAX_OPERATION_SECONDS/float(self.task.scene.get_timestep()))
        self.operations[place]=('placement',e,r.generation,deadline)
        self.operations[release]=('release',e,r.generation,deadline)
        return place,release

    def _placement_record(self,actor,arm,target):
        e=self._entry(actor,arm);r=self.book.record(e['entity'])
        if r is None or r.state!='HELD':raise ValueError('Placement requires a verified held object')
        target=np.asarray(target,dtype=float);expected=np.asarray(self.task.get_sort_target(type('Tag',(),{'canonical':arm})()))
        if target.shape!=(7,) or not np.isfinite(target).all() or not np.allclose(target,expected,atol=1e-7,rtol=0):
            raise ValueError('Placement target is not the registered sorting zone')
        return e,r,target

    def issue_descent(self,actor,arm,target):
        e,r,target=self._placement_record(actor,arm,target)
        operation=object()
        deadline=self.task._sim_step+math.ceil(self.MAX_OPERATION_SECONDS/float(self.task.scene.get_timestep()))
        self.operations[operation]=('descent',e,r.generation,deadline)
        self._descent_targets[operation]=target.copy()
        return operation

    def prepare_action(self,action):
        """Resolve only an opaque explicit placement descent, at planning time."""
        from envs.utils import ArmTag
        operation=action.args.get('_controlled_contact');item=self.operations.get(operation)
        if item is None or item[0]!='descent':return action
        _,e,generation,deadline=item;self._entry(e['entity'],e['arm'])
        r=self.book.record(e['entity'])
        if (self.active_action is not None or r is None or r.state!='HELD' or r.generation!=generation
                or e['support'].kind!='placement' or self.task._sim_step>deadline
                or action.action!='move' or action.arm_tag.canonical!=e['arm']):
            raise ValueError('Invalid measured placement descent operation')
        target=self._descent_targets.pop(operation,None)
        if target is None:raise ValueError('Replayed placement descent resolution')
        if e['index']==2:
            # The sorting predicate already requires an upright block. Keep
            # its measured orientation during the final translation, and land
            # its lowest corner on the registered support instead of twisting
            # toward a new orientation while an orientation hold is active.
            matrix=_matrix(e['actor'])
            if not np.isfinite(matrix).all() or matrix[2,1]<=.98:
                raise ValueError('Held block is not upright enough for translation-only placement')
            pose=np.asarray(self.task.get_arm_pose(ArmTag(e['arm'])),dtype=float)
            if pose.shape!=(7,) or not np.isfinite(pose).all():raise ValueError('Invalid measured descent pose')
            pose=pose.copy();corners=self._corners(e,matrix)
            pose[:2]+=target[:2]-matrix[:2,3]
            pose[2]+=e['support'].height-float(corners[:,2].min())
        else:
            pose=self.task.get_place_pose(e['actor'],ArmTag(e['arm']),target,pre_dis=0.,
                                         constrain='free',pre_dis_axis=[0.,0.,-1.])
        if np.asarray(pose).shape!=(7,) or not np.isfinite(pose).all():raise ValueError('Invalid refreshed descent pose')
        result=copy.copy(action);result.target_pose=list(pose);result.args=dict(action.args)
        self._prepared_descents.add(operation);self._resolved_descent_poses[operation]=list(pose)
        self.events.append(dict(step=self.task._sim_step,event='fresh_descent',arm=e['arm'],target_pose=list(pose)))
        return result

    def plan_action(self,action):
        operation=action.args.get('_controlled_contact');item=self.operations.get(operation)
        if item is None or item[0]!='descent' or item[1]['index']!=2:return None
        _,e,generation,deadline=item;self._entry(e['entity'],e['arm']);r=self.book.record(e['entity'])
        if (operation not in self._prepared_descents or operation in self._local_descent_plans
                or self.active_action is not None or r is None or r.state!='HELD' or r.generation!=generation
                or self.task._sim_step>deadline or action.action!='move' or action.arm_tag.canonical!=e['arm']
                or action.args.get('constraint_pose') is not None
                or list(action.target_pose)!=self._resolved_descent_poses.get(operation)):
            raise ValueError('Invalid one-use local descent planning request')
        plan=self._plan_setdown(e,action.target_pose)
        self._local_descent_plans[operation]=(plan,_local_plan_digest(plan))
        return plan

    def _plan_setdown(self,e,target,feedback=False,reference=None,descent=None):
        task=self.task
        from .triarm_contact_motion import plan_setdown
        recorded=None if task.need_plan else getattr(task,e['side']+'_move_to_pose')(target)
        if not task.need_plan and recorded is None:raise ValueError('Saved setdown trajectory unavailable')
        plan=plan_setdown(task,e,target,feedback=feedback,reference=reference,descent=descent,recorded_plan=recorded)
        if task.need_plan:getattr(task,e['side']+'_joint_path').append(copy.deepcopy(plan))
        self.events.append(dict(step=task._sim_step,event='local_setdown_plan',arm=e['arm'],
                                feedback=feedback,frames=len(plan['position'])))
        return plan

    def _support(self,e,kind):
        task=self.task;i=e['index']
        if kind=='pickup':
            surface=_entity(task.table);height=.740+task.table_z_bias
            center=_matrix(e['actor'])[:2,3];half=(.10,.10)
        else:
            surface=_entity(task.sort_zones[i]);height=task.SURFACE_Z+task.table_z_bias
            center=task.GOALS[i];half=task.ZONE_HALF-.005
        return SupportLease(surface,kind,height=height,center=center,half=half,
                            depth_limit=self.profile['depth_m'],speed_limit=self.profile['support_speed_m_s'])

    def begin_action(self,operation,control):
        if self.active_action is not None:raise ValueError('Nested contact action')
        if operation is None:return self._prepare_holding(control)
        item=self.operations.pop(operation,None)
        if item is None:raise ValueError('Invalid or replayed expert contact operation')
        kind,e,token,deadline=item;self._entry(e['entity'],e['arm']);task=self.task
        if task._sim_step>deadline:raise ValueError('Expert contact operation expired')
        if kind=='closing':
            if any(value is not None for key,value in control.items() if key!=e['side']+'_gripper'):
                raise ValueError('Controlled closure cannot move other joints concurrently')
            grip=control.get(e['side']+'_gripper')
            if grip is None or grip['num_step']!=300:raise ValueError('Uncalibrated closure duration')
            r=self.book.begin(token,actor=e['entity'],arm=e['arm'],scene=task.scene,episode=task.ep_num,step=task._sim_step)
            e.update(record=r,initial=_matrix(e['actor']),relative=None,previous_relative=None,
                     unilateral_since=None,lost_since=None,support=self._support(e,'pickup'),last_step=task._sim_step,
                     expected_drive_force=self.profile['drive_force_N'],holding_pending=False)
            actual_contact,allowed,force=self._check_support(e,e['support'])
            if not actual_contact or not allowed or force<=.05:
                raise ValueError('Pickup requires current loaded contact with the registered support')
            e['saved_drives']=[(j,j.get_stiffness(),j.get_damping(),j.get_force_limit(),j.get_drive_mode()) for j,_,_ in e['joints']]
            for j,_,_ in e['joints']:
                j.set_drive_property(self.profile['stiffness'],self.profile['damping'],force_limit=self.profile['drive_force_N'],mode='force')
            start=float(e['joints'][0][0].get_drive_target()[0]);n=grip['num_step'];dt=float(task.scene.get_timestep())
            if not math.isfinite(dt) or abs(dt-.004)>1e-9:raise ValueError('Uncalibrated contact timestep')
            scale=getattr(task.robot,e['side']+'_gripper_scale')
            targets=start-self.profile['target_speed_m_s']*dt*np.arange(1,n+1)
            if targets.min()<0 or targets.max()>scale[1]+1e-6:raise ValueError('Closure target outside calibrated opening')
            result=(targets-scale[0])/(scale[1]-scale[0]);control=dict(control)
            control[e['side']+'_gripper']=dict(result=result.tolist(),num_step=n,per_step=0.)
        else:
            r=self.book.record(e['entity'])
            if r is None or r.generation!=token or r.state!='HELD':raise ValueError('Stale held-object operation')
            if kind=='placement':e['support']=self._support(e,'placement')
            elif kind=='descent':
                if operation not in self._prepared_descents or e['support'].kind!='placement':
                    raise ValueError('Descent requires fresh measured placement resolution')
                if e['index']==2:
                    sealed=self._local_descent_plans.pop(operation,None)
                    if sealed is None:raise ValueError('Local descent has no verified plan')
                    plan,digest=sealed
                    if (control.get('third_arm') is not plan or _local_plan_digest(plan)!=digest
                            or any(value is not None for key,value in control.items() if key!='third_arm')):
                        raise ValueError('Local descent requires its unchanged verified single-arm plan')
                self._prepared_descents.remove(operation);self._resolved_descent_poses.pop(operation,None)
            elif kind=='release':
                self._validate_release_control(e,control)
                if e['support'].kind!='placement':raise ValueError('Release requires an explicit placement surface')
                self._approach_support(e)
                if task._sim_step>deadline:raise ValueError('Expert release operation expired during approach')
                actual_contact,allowed,force=self._check_support(e,e['support'])
                if not actual_contact or not allowed or force<=.05:
                    raise ValueError('Release requires current loaded contact with the registered support')
                self.book.release(e['entity'])
            else:raise ValueError('Unknown expert contact operation')
        self.active_action=(kind,e)
        self.events.append(dict(step=task._sim_step,event=kind,arm=e['arm'],generation=r.generation))
        return self._prepare_holding(control)

    def _validate_release_control(self,e,control):
        # This token authorizes only the existing 200-frame opening ramp plus
        # 100-frame hold. Validate before feedback can move any physical joint.
        key=e['side']+'_gripper'
        if any(value is not None for name,value in control.items() if name!=key):
            raise ValueError('Release cannot move other joints concurrently')
        grip=control.get(key)
        if not isinstance(grip,dict) or type(grip.get('num_step')) is not int or grip['num_step']!=300:
            raise ValueError('Uncalibrated release stream duration')
        try:
            values=np.asarray(grip['result'],dtype=float);step=float(grip['per_step'])
        except (KeyError,TypeError,ValueError) as error:
            raise ValueError('Invalid release stream') from error
        if values.shape!=(300,) or not np.isfinite(values).all() or not math.isfinite(step):
            raise ValueError('Nonfinite or malformed release stream')
        if not 0<=values[0]<1 or not 0<step<=.005:
            raise ValueError('Release requires an opening direction')
        expected=np.r_[np.linspace(values[0],1.,200),np.ones(100)]
        if not np.allclose(values,expected,atol=1e-7,rtol=0) or abs(step-(1-values[0])/200)>1e-8:
            raise ValueError('Release differs from the calibrated opening stream')
        scale=getattr(self.task.robot,e['side']+'_gripper_scale')
        targets=np.array([float(j.get_drive_target()[0]) for j,_,_ in e['joints']])
        if not np.isfinite(targets).all() or np.any(values[0]*(scale[1]-scale[0])+scale[0]<targets-1e-6):
            raise ValueError('Release stream would first close the jaws')

    def _prepare_holding(self,control):
        """Write one measured holding target on the first explicit expert move.

        Keep the calibrated closing controller for the entire closing action.
        The grip command is scoped to this action, never a policy permission.
        """
        for e in self.active_entries():
            if not e.get('holding_pending') or control.get(e['side']+'_arm') is None:continue
            if self._holding_command is not None:raise ValueError('Concurrent holding initialization is unsupported')
            key=e['side']+'_gripper'
            if control.get(key) is not None:raise ValueError('Conflicting holding gripper command')
            q=np.asarray(e['art'].get_qpos())[e['jaw_indices']]
            if q.shape!=(2,) or not np.isfinite(q).all() or abs(q[0]-q[1])>.001:
                raise ValueError('No calibrated centered jaw opening for hold')
            target=float(np.mean(q)-.002);scale=getattr(self.task.robot,e['side']+'_gripper_scale')
            if not 0<target<float(q.min()) or not scale[0]<=target<=scale[1]:
                raise ValueError('Invalid holding compression target')
            command=dict(result=[(target-scale[0])/(scale[1]-scale[0])],num_step=1,per_step=0.)
            control=dict(control);control[key]=command
            self._set_holding_force(e);e['holding_pending']=False
            self._holding_command=(key,command)
            if self.active_action is None:self.active_action=('holding',e)
            self.events.append(dict(step=self.task._sim_step,event='holding_target',arm=e['arm'],
                                    measured_jaws=q.tolist(),target_m=target))
        return control

    def _approach_support(self,e):
        """Bounded expert setdown; all motion uses the normal execution guard."""
        from envs.utils import ArmTag
        support=e['support'];task=self.task;record=self.book.record(e['entity'])
        if record is None or record.state!='HELD' or support.kind!='placement':
            raise ValueError('Feedback setdown requires explicit held placement authority')
        moved=0.;start=task._sim_step
        reference=np.array(task.get_arm_pose(ArmTag(e['arm'])),dtype=float) if e['index']==2 else None
        for attempt in range(9):
            actual,allowed,force=self._check_support(e,support)
            corners=self._corners(e);gap=float(corners[:,2].min())-support.height
            self.events.append(dict(step=task._sim_step,event='support_approach',arm=e['arm'],
                                    gap_m=gap,force_N=force,commanded_descent_m=moved))
            if actual and allowed and force>.05:return
            if (gap>.003 or gap<-support.depth_limit or
                    np.any(corners[:,:2].min(axis=0)<np.array(support.center)-support.half) or
                    np.any(corners[:,:2].max(axis=0)>np.array(support.center)+support.half)):
                raise ValueError('Outside bounded feedback placement region')
            if attempt==8:raise ValueError('Feedback placement iteration budget exhausted')
            dt=float(task.scene.get_timestep())
            if not math.isfinite(dt) or abs(dt-.004)>1e-9:raise ValueError('Uncalibrated contact timestep')
            if (task._sim_step-start)*dt>=6.:raise ValueError('Feedback placement physical-time budget exhausted')
            step=min(.0005,max(0.,gap)+.0001,.003-moved)
            if step<.00001:raise ValueError('Feedback placement descent budget exhausted')
            if not callable(getattr(task,e['side']+'_move_to_pose',None)):
                raise ValueError('Feedback placement planner unavailable')
            if e['index']==2:
                # Accumulate bounded commands from one reference. Re-anchoring
                # each segment to measured FK would accumulate tracking bias.
                target=reference.copy();target[2]-=moved+step
                plan=self._plan_setdown(e,target,feedback=True,reference=reference,descent=moved+step)
            else:
                target=np.array(task.get_arm_pose(ArmTag(e['arm'])),dtype=float);target[2]-=step
                plan=getattr(task,e['side']+'_move_to_pose')(target)
            if plan is None or plan.get('status')!='Success' or not 1<=len(plan['position'])<=250:
                raise ValueError('Feedback placement plan unavailable or exceeds frame bound')
            if (task._sim_step-start+len(plan['position']))*dt>6.:
                raise ValueError('Feedback placement physical-time budget exhausted')
            moved+=step
            if task.take_dense_action({e['side']+'_arm':plan}) is False:
                raise ValueError('Feedback placement execution rejected')

    def finish_action(self,success):
        action=self.active_action;self.active_action=None;self._holding_command=None
        if action is None:return
        kind,e=action
        if not success:self.fault('Controlled action failed');return
        if kind=='closing':
            self.book.finish_close(e['entity']);e['holding_pending']=True
        if kind=='release' and self.book.record(e['entity']) is not None:
            self.fault('Release ended without verified separation');raise ValueError('Release not confirmed')

    def validate_controls(self,control,policy):
        active=self.active_entries()
        if policy and (active or self.active_action is not None):raise ValueError('Policy contact authority is not enabled')
        if not policy and self._holding_command is not None:
            key,command=self._holding_command
            if control.get(key) is command:control=dict(control);control.pop(key)
        for e in active:
            if control.get(e['side']+'_gripper') is not None and (
                    self.active_action is None or self.active_action[1] is not e
                    or self.active_action[0] not in ('closing','release')):
                raise ValueError('Held gripper update requires a fresh expert operation')

    def active_entries(self):
        result=[]
        for e in self.entries.values():
            r=self.book.record(e['entity'])
            if r is not None:
                self._entry(e['entity'],e['arm'])
                if r is not e['record'] or r.state not in ('CLOSING','HELD','RELEASING'):
                    raise ValueError('Invalid held record generation/state')
                result.append(e)
        return result

    def fault(self,reason):
        if self.book.failure is not None:return
        self.book.fault(reason);self.operations.clear();self.active_action=None;self._holding_command=None
        self._descent_targets.clear();self._prepared_descents.clear();self._local_descent_plans.clear();self._resolved_descent_poses.clear()
        self.events.append(dict(step=self.task._sim_step,event='FAULT',reason=str(reason)))

    def extra_pairs(self,objects,pairs):
        known={frozenset(p) for p in pairs};result=list(pairs)
        for e in self.active_entries():
            for other in objects:
                pair=(e['key'],other)
                if other!=e['key'] and frozenset(pair) not in known:
                    result.append(pair);known.add(frozenset(pair))
        return result

    def _corners(self,e,matrix=None):
        t=_matrix(e['actor']) if matrix is None else matrix
        lo=self.task.LOCAL_MIN;hi=self.task.LOCAL_MAX
        local=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
        return local@t[:3,:3].T+t[:3,3]

    def capture_contact_frames(self):
        """Bind solver contact coordinates to the poses before integration.

        PhysX exposes the step's world contact points after integrating motion.
        Transforming them by the new finger poses shifts the apparent pad by
        one timestep of motion. Forces/slip and current collision checks still
        use their original measured evidence and limits.
        """
        self._native_contact_frames={f.entity:_matrix(f.entity).copy()
            for e in self.entries.values() for f in e['fingers']}
        self._native_contact_step=self.task._sim_step+1

    def finger_contact_points(self,first,second):
        points=self._points(first,second,np.eye(4))
        if not points:return []
        if (self._native_contact_step!=self.task._sim_step
                or self._native_contact_frames is None or first not in self._native_contact_frames):
            raise ValueError('Missing current solver-step finger pose snapshot')
        inverse=np.linalg.inv(self._native_contact_frames[first])
        return [dict(local=(inverse@np.r_[p['local'],1])[:3],
                     normal=inverse[:3,:3]@p['normal'],impulse=inverse[:3,:3]@p['impulse'],
                     separation=p['separation']) for p in points]

    def _contact_rows(self):
        return self.task.scene.get_contacts()

    def _points(self,first,second,frame):
        inverse=np.linalg.inv(frame);points=[]
        for contact in self._contact_rows():
            bodies=[b.entity for b in contact.bodies]
            if not ((bodies[0] is first and bodies[1] is second) or (bodies[1] is first and bodies[0] is second)):continue
            sign=1 if bodies[0] is first else -1
            for p in contact.points:
                points.append(dict(local=(inverse@np.r_[p.position,1])[:3],
                    normal=inverse[:3,:3]@np.asarray(p.normal)*sign,
                    impulse=inverse[:3,:3]@np.asarray(p.impulse)*sign,separation=float(p.separation)))
        return points

    def _check_support(self,e,support,*,actual_contact_required=False):
        from sapien.physx import PhysxRigidDynamicComponent
        dt=float(self.task.scene.get_timestep());entity=e['entity'];corners=self._corners(e)
        points=self._points(entity,support.surface,np.eye(4))
        for p in points:
            if (any(np.asarray(p[k]).shape!=(3,) or not np.isfinite(p[k]).all() for k in ('local','normal','impulse'))
                    or not math.isfinite(p['separation']) or abs(np.linalg.norm(p['normal'])-1)>.001):
                raise ValueError('Invalid native support contact evidence')
        actual_contact=bool(any(p['separation']<=0 or np.linalg.norm(p['impulse'])>.001*dt for p in points))
        if actual_contact_required:
            actual_contact=actual_contact or any(np.linalg.norm(p['impulse'])>0 for p in points)
        # PhysX speculative contact points may have a small positive separation
        # while exported FCL hulls touch. As with finger pads, bounded native
        # proximity is geometry evidence, but it is NOT proof of bearing load.
        near_contact=bool(any(p['separation']<=.001 or np.linalg.norm(p['impulse'])>.001*dt for p in points))
        force=sum(float(np.linalg.norm(p['impulse'])/dt) for p in points)
        e['last_support_sample']=dict(step=self.task._sim_step,actual_contact=actual_contact,near_contact=near_contact,
            force_N=force,bottom_m=float(corners[:,2].min()),height_m=support.height,
            points=[{k:np.asarray(v).tolist() for k,v in p.items()} for p in points])
        if force>self.profile['force_N'] or any(p['separation']<-self.profile['depth_m'] for p in points):
            raise ValueError('Support force or depth limit exceeded')
        if any((p['separation']<=.001 or np.linalg.norm(p['impulse'])>.001*dt) and p['normal'][2]<.9 for p in points):
            raise ValueError('Invalid support contact direction')
        body=entity.find_component_by_type(PhysxRigidDynamicComponent)
        if body is None:raise ValueError('Target is no longer a dynamic rigid body')
        evidence_kwargs=dict(actual_contact=actual_contact) if actual_contact_required else {}
        allowed=support.observe(surface=support.surface,contact=near_contact,bottom=float(corners[:,2].min()),
                                xy_bounds=(corners[:,:2].min(axis=0),corners[:,:2].max(axis=0)),vertical_speed=float(body.linear_velocity[2]),**evidence_kwargs)
        return actual_contact,allowed,force

    def _verify_drive_properties(self,e):
        expected=(self.profile['stiffness'],self.profile['damping'],e['expected_drive_force'])
        for j,_,_ in e['joints']:
            actual=(j.get_stiffness(),j.get_damping(),j.get_force_limit())
            if not np.isfinite(actual).all() or not np.allclose(actual,expected,atol=1e-6,rtol=0) or j.get_drive_mode()!='force':
                raise ValueError('Controlled gripper drive properties changed unexpectedly')

    def _set_holding_force(self,e):
        if self.holding_drive_force==e['expected_drive_force']:return
        for j,_,_ in e['joints']:
            j.set_drive_property(self.profile['stiffness'],self.profile['damping'],force_limit=self.holding_drive_force,mode='force')
        e['expected_drive_force']=self.holding_drive_force
        self._verify_drive_properties(e)

    def classify_current(self,answer):
        from mplib.sapien_utils.conversion import convert_object_name
        task=self.task;dt=float(task.scene.get_timestep());evidence={};summaries=[]
        if not math.isfinite(dt) or abs(dt-.004)>1e-9:raise ValueError('Uncalibrated contact timestep')
        for e in self.active_entries():
            self._verify_drive_properties(e)
            r=e['record'];entity=e['entity'];matrix=_matrix(e['actor']);anchor=_matrix(e['anchor'].entity)
            relative=np.linalg.inv(anchor)@matrix
            jaw_velocity=np.asarray(e['art'].get_qvel())[e['jaw_indices']]
            sample=dict(step=task._sim_step,arm=e['arm'],state=r.state,object_matrix=matrix.tolist(),anchor_matrix=anchor.tolist(),
                        jaw_qpos=np.asarray(e['art'].get_qpos())[e['jaw_indices']].tolist(),jaw_qvel=jaw_velocity.tolist(),
                        jaw_targets=[float(j.get_drive_target()[0]) for j,_,_ in e['joints']],
                        drive_limits=[j.get_force_limit() for j,_,_ in e['joints']])
            self.last_sample=sample
            if not self.history or (self.history[-1]['step'],self.history[-1]['arm'])!=(task._sim_step,e['arm']):
                self.history.append(sample)
                if len(self.history)>200:self.history.pop(0)
            if not np.isfinite(jaw_velocity).all():raise ValueError('Invalid measured jaw velocity')
            if r.state=='CLOSING' and np.max(np.abs(jaw_velocity))>self.MAX_CLOSING_JAW_SPEED_M_S:
                raise ValueError('Actual closing jaw speed exceeds calibrated envelope')
            results=[]
            for index,finger in enumerate(e['fingers']):
                points=self.finger_contact_points(finger.entity,entity)
                try:
                    metric=check_pad(points,self.profile['pads'][e['index']][index],dt=dt,
                                     force_limit=self.profile['force_N'],depth_limit=self.profile['depth_m'])
                except ValueError as error:
                    sample['invalid_finger']=dict(index=index,error=str(error),
                        force_N=sum(float(np.linalg.norm(p['impulse'])/dt) for p in points),
                        points=[{k:np.asarray(v).tolist() for k,v in p.items()} for p in points])
                    raise
                evidence[frozenset((e['key'],e['finger_keys'][index]))]=metric['contact']
                results.append(metric)
            sample['fingers']=results
            bilateral=bool(all(p['loaded'] for p in results));separated=bool(not any(p['contact'] for p in results))
            stable=True
            if e['previous_relative'] is not None:
                change=np.linalg.inv(e['previous_relative'])@relative
                stable=bool(np.linalg.norm(change[:3,3])<=self.profile['step_slip_m'] and
                            math.acos(float(np.clip((np.trace(change[:3,:3])-1)/2,-1,1)))<=self.profile['step_turn_rad'])
            if r.state=='CLOSING':
                if np.linalg.norm(matrix[:3,3]-e['initial'][:3,3])>self.profile['closing_displacement_m']:
                    raise ValueError('Closing displaced the target beyond its bound')
                if any(p['loaded'] for p in results) and not bilateral:
                    if e['unilateral_since'] is None:e['unilateral_since']=task._sim_step
                    if (task._sim_step-e['unilateral_since'])*dt>self.profile['unilateral_seconds']:raise ValueError('One-sided contact timeout')
                elif bilateral:e['unilateral_since']=None
            if r.state=='HELD' and e['relative'] is not None:
                slip=np.linalg.inv(e['relative'])@relative
                angle=math.acos(float(np.clip((np.trace(slip[:3,:3])-1)/2,-1,1)))
                slip_distance=float(np.linalg.norm(slip[:3,3]));sample.update(slip_m=slip_distance,turn_rad=angle)
                if slip_distance>self.profile['slip_m'] or angle>self.profile['turn_rad']:
                    raise ValueError(f'Held object slipped or rotated outside its bound: slip_m={slip_distance:.8f}, turn_rad={angle:.8f}')
                if not bilateral:
                    if e['lost_since'] is None:e['lost_since']=task._sim_step
                    if (task._sim_step-e['lost_since'])*dt>self.profile['lost_contact_seconds']:raise ValueError('Held contact lost')
                else:e['lost_since']=None
            support=e['support'];actual_contact,allowed,force=self._check_support(e,support)
            evidence[frozenset((e['key'],convert_object_name(support.surface)))]=allowed
            previous_state=r.state
            if task._sim_step>e['last_step']:
                state=self.book.observe(entity,step=task._sim_step,dt=dt,bilateral=bilateral,separated=separated,
                                        stable=stable if r.state!='RELEASING' else bool(stable and actual_contact and allowed and force>.05))
                e['previous_relative']=relative;e['last_step']=task._sim_step
                if state=='HELD' and previous_state=='CLOSING':
                    e['relative']=relative.copy()
                    self.events.append(dict(step=task._sim_step,event='HELD',arm=e['arm'],holding_drive_force_N=e['expected_drive_force']))
                if state=='FREE':
                    for j,k,d,f,mode in e['saved_drives']:j.set_drive_property(k,d,force_limit=f,mode=mode)
                    self.events.append(dict(step=task._sim_step,event='FREE',arm=e['arm']))
            summaries.append(dict(arm=e['arm'],state=r.state,fingers=results,support_force_N=force))
        collisions=[]
        for pair in answer['collisions']:
            key=frozenset(pair)
            if key not in evidence:collisions.append(pair)
            elif not evidence[key]:raise ValueError('Native collision has no valid controlled-contact evidence: '+str(pair))
        self.last_evidence=summaries
        return dict(answer,collisions=collisions)

    def shadow_context(self,objects):
        """Fresh per-preflight carried poses and support leases, never live writes."""
        result=[]
        for e in self.active_entries():
            pose=_matrix(e['actor']);anchor=_matrix(e['anchor'].entity)
            result.append(dict(entry=e,object=objects[e['key']],relative=np.linalg.inv(anchor)@pose,
                               carried=e['record'].state in ('HELD','RELEASING'),support=copy.copy(e['support'])))
        return result

    def update_shadow(self,context,objects):
        for item in context:
            e=item['entry']
            if item['carried']:
                pose=objects[e['anchor_key']].pose.to_transformation_matrix()@item['relative']
                objects[e['key']]=moved_copy(item['object'],pose)

    def classify_shadow(self,context,objects,answer):
        from mplib.sapien_utils.conversion import convert_object_name
        allowed=set()
        for item in context:
            e=item['entry'];support=item['support']
            allowed.update(frozenset((e['key'],key)) for key in e['finger_keys'])
            matrix=objects[e['key']].pose.to_transformation_matrix();corners=self._corners(e,matrix)
            support_pair=frozenset((e['key'],convert_object_name(support.surface)))
            hit=any(frozenset(p)==support_pair for p in answer['collisions'])
            # Time/impulse limits require actual physics; geometry and one-way
            # departure are still checked for every predicted support contact.
            okay=support.observe(surface=support.surface,contact=hit,bottom=float(corners[:,2].min()),
                                  xy_bounds=(corners[:,:2].min(axis=0),corners[:,:2].max(axis=0)),vertical_speed=0.)
            if okay:allowed.add(support_pair)
        return dict(answer,collisions=[p for p in answer['collisions'] if frozenset(p) not in allowed])
