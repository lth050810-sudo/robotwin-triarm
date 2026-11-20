"""Cube-local closure. Imported production contact enforcement is unchanged."""
import sys,copy
from pathlib import Path
import numpy as np
from .cube_candidate import CubeContactController
from envs.robot.triarm_contact import _matrix
from .closing_curve import three_stage_targets
from .settling import settling_elapsed
from sapien.physx import PhysxRigidDynamicComponent

def validate_preparation(controller,item,control):
    kind,e,token,deadline=item;task=controller.task
    if kind!='closing' or controller.active_action is not None:
        raise ValueError('Nested or invalid cube preparation')
    controller._entry(e['entity'],e['arm'])
    if task._sim_step>deadline:raise ValueError('Expert contact operation expired')
    grip=control.get(e['side']+'_gripper')
    if (any(v is not None for k,v in control.items() if k!=e['side']+'_gripper')
            or not isinstance(grip,dict) or grip.get('num_step')!=300):
        raise ValueError('Invalid cube closing controls')
    # Run the original authority check on copied bookkeeping. No live token
    # is consumed and no contact record/exception is enabled during centering.
    trial=copy.copy(controller.book)
    trial._tokens=controller.book._tokens.copy();trial._records=controller.book._records.copy()
    trial.begin(token,actor=e['entity'],arm=e['arm'],scene=task.scene,episode=task.ep_num,step=task._sim_step)

def centering_offset(contacts,evidence):
    q=np.asarray(contacts,dtype=float)
    normals=np.array([v['normal'] for v in evidence]);coeff=np.array([v['coefficient'] for v in evidence])
    if (q.shape!=(2,) or normals.shape!=(2,3) or coeff.shape!=(2,)
            or not np.isfinite(np.r_[q,normals.ravel(),coeff]).all()
            or np.any(coeff<.95) or np.dot(normals[0],normals[1])>-.99):
        raise ValueError('Invalid opposing pad geometry')
    axis=normals[0]/coeff[0]-normals[1]/coeff[1]
    delta=-(q[0]-q[1])*axis/np.dot(axis,axis)
    if np.linalg.norm(delta)>.001:raise ValueError('Cube centering correction exceeds one mm')
    return delta

def consistent_lift_velocity(plan):
    q=np.asarray(plan['position'],dtype=float)
    if q.ndim!=2 or q.shape[0]<3 or not np.isfinite(q).all():
        raise ValueError('Invalid cube lift path')
    velocity=np.gradient(q,.004,axis=0);velocity[0]=0.;velocity[-1]=0.
    return dict(plan,velocity=velocity)

def contact_jaws(controller,e):
    """Solve opening where each actual inner pad plane reaches cube support."""
    cube=_matrix(e['actor']);half=(controller.task.LOCAL_MAX-controller.task.LOCAL_MIN)/2
    q=np.asarray(e['art'].get_qpos())[e['jaw_indices']];values=[];evidence=[]
    for i,(joint,_,_) in enumerate(e['joints']):
        if joint.get_type()!='prismatic':raise ValueError('Cube schedule requires prismatic jaws')
        pad=controller.profile['pads'][e['index']][i]
        if 'triangles' in pad:
            triangles=np.asarray(pad['triangles']);weights=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
            local=np.average(triangles.mean(1),axis=0,weights=weights)
        else:
            local=(np.asarray(pad['lower'])+pad['upper'])/2;local[pad['axis']]=pad['surface']
        finger=_matrix(e['fingers'][i].entity);point=finger[:3,:3]@local+finger[:3,3]
        normal=finger[:3,:3]@np.asarray(pad['reaction']);normal/=np.linalg.norm(normal)
        toward=cube[:3,3]-point
        if np.dot(normal,toward)<0:normal=-normal
        axis=joint.get_global_pose().to_transformation_matrix()[:3,0]
        coefficient=-float(np.dot(normal,axis))
        if coefficient<.95:raise ValueError('Jaw axis does not close toward cube pad')
        gap=float(np.dot(normal,toward)-np.sum(np.abs(normal@cube[:3,:3])*half))
        if gap<=0:raise ValueError('Staged closure requires initially separated pads')
        value=float(q[i]-gap/coefficient);values.append(value)
        evidence.append(dict(q=float(q[i]),gap_m=gap,coefficient=coefficient,contact_q=value,normal=normal.tolist()))
    return values,evidence

class StagedController(CubeContactController):
    def _closing_targets(self,e,start,contacts,scale):
        return three_stage_targets(start,contacts,scale)
    def _move_centering(self,e,target):
        from envs.utils import ArmTag
        return self.task.move(self.task.move_to_pose(ArmTag(e['arm']),target))
    def _approach_support(self,e):
        first_event=len(self.events)
        try:return super()._approach_support(e)
        except ValueError as error:
            if e['index']!=2 or str(error)!='Feedback placement descent budget exhausted':raise
            attempts=[v for v in self.events[first_event:] if v.get('event')=='support_approach' and v.get('arm')==e['arm']]
            if not attempts or abs(attempts[-1]['commanded_descent_m']-.003)>1e-12:raise
        # No further target displacement: allow the already checked final
        # command to settle, within the ORIGINAL six-second feedback window.
        # Every physical step retains before/after collision/contact guards.
        task=self.task;support=e['support'];start=attempts[0]['step'];wait_start=task._sim_step
        dt=float(task.scene.get_timestep())
        if not np.isfinite(dt) or abs(dt-.004)>1e-9:raise ValueError('Uncalibrated contact timestep')
        while True:
            record=self.book.record(e['entity'])
            if record is None or record.state!='HELD' or support.kind!='placement':
                raise ValueError('Cube support wait lost held placement authority')
            actual,allowed,force=self._check_support(e,support)
            if actual and allowed and force>.05:
                self.events.append(dict(step=task._sim_step,event='cube_support_wait_complete',arm=e['arm'],
                                        steps=task._sim_step-wait_start,commanded_descent_m=.003,force_N=force))
                return
            corners=self._corners(e);gap=float(corners[:,2].min())-support.height
            if (not np.isfinite(corners).all() or gap>.003 or gap<-support.depth_limit
                    or np.any(corners[:,:2].min(axis=0)<np.array(support.center)-support.half)
                    or np.any(corners[:,:2].max(axis=0)>np.array(support.center)+support.half)):
                raise ValueError('Outside bounded feedback placement region')
            if (task._sim_step-start+1)*dt>6.+1e-12:
                raise ValueError('Feedback placement physical-time budget exhausted')
            task._step_scene()
    def prepare_action(self,action):
        if action.args.pop('_cube_open_descent',False):
            if action.arm_tag.canonical!='arm_2' or self.active_action is not None:
                raise ValueError('Invalid cube pre-descent preparation')
            e=self._entry(self.task.block_2,'arm_2')
            if self.book.record(e['entity']) is not None:raise ValueError('Open descent cannot prepare held cube')
            elapsed=0.;start=self.task._sim_step
            for _ in range(250):
                self.task._step_scene()
                elapsed=settling_elapsed(elapsed,e['anchor'].linear_velocity,e['anchor'].angular_velocity,float(self.task.scene.get_timestep()))
                if elapsed>=.1-1e-10:break
            else:raise ValueError('Open gripper did not settle before cube descent')
            self.events.append(dict(step=self.task._sim_step,event='cube_open_descent_settled',arm=e['arm'],steps=self.task._sim_step-start))
        return super().prepare_action(action)

    def _prepare_holding(self,control):
        # Preserve the target and drive that just achieved native HELD. The
        # wooden-block squeeze step is not calibrated for this 50 g cube.
        for e in self.active_entries():
            if control.get(e['side']+'_arm') is None:continue
            transport=(self.active_action is not None and self.active_action[0]=='placement'
                       and self.active_action[1] is e and not e.get('cube_transport_hold'))
            if not e.get('holding_pending') and not transport:continue
            key=e['side']+'_gripper'
            if self._holding_command is not None or control.get(key) is not None:
                raise ValueError('Conflicting holding gripper command')
            q=np.asarray(e['art'].get_qpos())[e['jaw_indices']]
            targets=np.array([float(j.get_drive_target()[0]) for j,_,_ in e['joints']])
            scale=getattr(self.task.robot,e['side']+'_gripper_scale')
            if (q.shape!=(2,) or targets.shape!=(2,) or not np.isfinite(np.r_[q,targets]).all()
                    or abs(q[0]-q[1])>.001 or abs(targets[0]-targets[1])>1e-8
                    or not 0<targets[0]<q.min() or not scale[0]<=targets[0]<=scale[1]):
                raise ValueError('Invalid verified cube holding target')
            target=float(targets[0])
            command=dict(result=[(target-scale[0])/(scale[1]-scale[0])],num_step=1,per_step=0.)
            if transport:
                if float(self._corners(e)[:,2].min())<=e['support'].height+e['support'].depth_limit:
                    raise ValueError('Transport squeeze requires actual support clearance')
                final=float(q.mean()-.002)
                if not max(0.,scale[0])<final<=target:
                    raise ValueError('Invalid original transport compression target')
                frames=int(np.ceil((target-final)/(.003*.004)))+1
                if frames>len(control[e['side']+'_arm']['position']):
                    raise ValueError('No transport squeeze window in existing placement move')
                values=np.linspace(target,final,frames)
                command=dict(result=((values-scale[0])/(scale[1]-scale[0])).tolist(),num_step=frames,per_step=0.)
                self._set_holding_force(e);e['cube_transport_hold']=True
            control=dict(control);control[key]=command
            if not transport:control[e['side']+'_arm']=consistent_lift_velocity(control[e['side']+'_arm'])
            e['holding_pending']=False;self._holding_command=(key,command)
            if self.active_action is None:self.active_action=('holding',e)
            self.events.append(dict(step=self.task._sim_step,event='cube_transport_squeeze' if transport else 'cube_holding_continuity',
                                    arm=e['arm'],measured_jaws=q.tolist(),target_m=target,
                                    target_end_m=final if transport else target,frames=command['num_step']))
        return control

    def begin_action(self,operation,control):
        item=self.operations.get(operation);prepared=None
        if item is not None and item[0]=='closing':
            validate_preparation(self,item,control)
            e=item[1];side=e['side'];scale=getattr(self.task.robot,side+'_gripper_scale')
            # Bounded expert settling before the original 300-frame closure.
            # Every step still runs the existing before/after collision guard.
            cumulative=np.zeros(3);nominal=None
            for attempt in range(3):
                elapsed=0.;start_step=self.task._sim_step
                for _ in range(250):
                    if self.task._sim_step>=item[3]:raise ValueError('Expert contact operation expired during settling')
                    self.task._step_scene()
                    elapsed=settling_elapsed(elapsed,e['anchor'].linear_velocity,e['anchor'].angular_velocity,float(self.task.scene.get_timestep()))
                    if elapsed>=.1-1e-10:break
                else:raise ValueError('Gripper anchor did not settle within one second')
                self.events.append(dict(step=self.task._sim_step,event='cube_anchor_settled',arm=e['arm'],
                    steps=self.task._sim_step-start_step,stable_seconds=elapsed,
                    linear_velocity=e['anchor'].linear_velocity.tolist(),angular_velocity=e['anchor'].angular_velocity.tolist()))
                contacts,evidence=contact_jaws(self,e)
                if np.ptp(contacts)<=.001:break
                if attempt==2:raise ValueError('Cube centering did not converge in two corrections')
                delta=centering_offset(contacts,evidence);cumulative+=delta
                if np.linalg.norm(cumulative)>.0015:raise ValueError('Cumulative cube centering exceeds1.5mm')
                if nominal is None:
                    chosen=next(row for row in reversed(self.task.candidate_evidence) if row['arm']==e['arm'] and row['accepted'])
                    nominal=np.array(chosen['grasp'],dtype=float)
                target=nominal.copy();target[:3]+=cumulative
                self.events.append(dict(step=self.task._sim_step,event='cube_recenter',arm=e['arm'],
                    contact_q=contacts,offset_m=delta.tolist(),target=target.tolist()))
                from envs.utils import ArmTag
                if not self._move_centering(e,target):
                    raise ValueError('Guarded cube centering move rejected')
            start=float(e['joints'][0][0].get_drive_target()[0])
            try:stream=self._closing_targets(e,start,contacts,scale)
            except ValueError as exc:
                raise ValueError(str(exc)+f'; start={start}, contacts={contacts}, limits={scale}') from exc
            prepared=(e,stream,scale,evidence)
        # Original tokens, loaded support, force limits and state machine apply.
        result=super().begin_action(operation,control)
        if prepared is not None:
            e,stream,scale,evidence=prepared;key=e['side']+'_gripper'
            e['cube_transport_hold']=False
            result=dict(result);result[key]=dict(result[key],result=((stream-scale[0])/(scale[1]-scale[0])).tolist())
            self.events.append(dict(step=self.task._sim_step,event='cube_staged_closing',arm=e['arm'],
                         fast_m_s=.03,approach_m_s=.015,slow_m_s=.003,frames=300,geometry=evidence,
                         target_start=float(e['joints'][0][0].get_drive_target()[0]),target_end=float(stream[-1])))
        return result

