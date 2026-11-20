"""Bounded local held-object setdown planning; the caller must run the execution guard.

Only the calibrated woodenblock expert uses this translation-only planner.
It writes neither the live articulation nor the object's pose. Native FK checks
all planned samples; normal self/world/carried collision checks remain required.
"""
import math
import numpy as np
import transforms3d as t3d


def _rotation_error(first,second):
    # SAPIEN returns float32 matrices; trace/acos falsely reports ~0.3mrad
    # when two identical rotations have a slightly non-orthonormal matrix.
    # Recover normalized rotations before computing their relative angle.
    a=t3d.quaternions.mat2quat(first);b=t3d.quaternions.mat2quat(second)
    relative=t3d.quaternions.qmult(t3d.quaternions.qconjugate(a),b)
    return 2*math.atan2(float(np.linalg.norm(relative[1:])),abs(float(relative[0])))


def plan_setdown(task,entry,target,*,feedback=False,reference=None,descent=None,recorded_plan=None):
    import sapien.core as sapien
    import transforms3d as t3d
    from envs.utils import ArmTag
    side=entry['side'];arm_index=entry['index']
    if (type(arm_index) is not int or not 0<=arm_index<3
            or side!=('left','right','third')[arm_index] or entry['record'].state!='HELD'
            or entry['support'].kind!='placement'):
        raise ValueError('Local setdown requires the held registered arm placement')
    dt=float(task.scene.get_timestep())
    if not math.isfinite(dt) or abs(dt-.004)>1e-9:raise ValueError('Uncalibrated setdown timestep')
    current=np.asarray(task.get_arm_pose(ArmTag('arm_'+str(arm_index))),dtype=float);target=np.asarray(target,dtype=float)
    if current.shape!=(7,) or target.shape!=(7,) or not np.isfinite(current).all() or not np.isfinite(target).all():
        raise ValueError('Invalid measured setdown pose')
    if abs(np.linalg.norm(current[3:])-1)>1e-6 or abs(np.linalg.norm(target[3:])-1)>1e-6:
        raise ValueError('Invalid setdown orientation')
    rotation_current=t3d.quaternions.quat2mat(current[3:]);rotation_target=t3d.quaternions.quat2mat(target[3:])
    turn=_rotation_error(rotation_target,rotation_current)
    if turn>(.01 if feedback else 1e-6):raise ValueError('Setdown orientation correction exceeds its bound')
    delta=target[:3]-current[:3]
    if feedback:
        reference=np.asarray(reference,dtype=float)
        if (reference.shape!=(7,) or not np.isfinite(reference).all() or type(descent) not in (int,float)
                or not math.isfinite(descent) or not 0<descent<=.003+1e-12):
            raise ValueError('Feedback requires a bounded fixed command reference')
        expected=reference.copy();expected[2]-=descent
        if not np.allclose(target,expected,atol=1e-12,rtol=0):raise ValueError('Feedback target differs from cumulative command')
        horizontal=.001;vertical=.003
    else:horizontal=.005;vertical=.09
    if np.linalg.norm(delta[:2])>horizontal or not -vertical-1e-12<=delta[2]<0:
        raise ValueError('Outside bounded local setdown translation')
    motion_frames=51 if feedback else 251
    frames=motion_frames+100 if feedback else motion_frames
    art=entry['art'];q0=np.asarray(art.get_qpos(),dtype=float);physical_step=task._sim_step
    joints=art.get_active_joints();names=[j.get_name() for j in joints]
    indices=[names.index(j.get_name()) for j in getattr(task.robot,side+'_arm_joints')]
    if q0.shape!=(len(joints),) or not indices or len(set(indices))!=len(indices) or not np.isfinite(q0).all():
        raise ValueError('Invalid local setdown joint state')
    limits=np.asarray(art.get_qlimits(),dtype=float)
    if limits.shape!=(len(q0),2) or np.isnan(limits).any() or np.any(limits[:,0]>limits[:,1]):
        raise ValueError('Invalid local setdown joint limits')
    mask=np.zeros(len(q0),dtype=np.int32);mask[indices]=1
    links=art.get_links();index=next(i for i,l in enumerate(links) if l.get_name()==entry['anchor'].entity.get_name())
    root=np.asarray(links[0].pose.to_transformation_matrix(),dtype=float)
    anchor=np.asarray(entry['anchor'].entity.pose.to_transformation_matrix(),dtype=float)
    if not np.isfinite(root).all() or not np.isfinite(anchor).all():raise ValueError('Invalid native link pose')
    invroot=np.linalg.inv(root);model=art.create_pinocchio_model();model.compute_forward_kinematics(q0)
    if not np.allclose(root@model.get_link_pose(index).to_transformation_matrix(),anchor,atol=2e-6,rtol=0):
        raise ValueError('Native FK disagrees with the measured scene')
    goal_rotation=rotation_target@rotation_current.T@anchor[:3,:3]
    qstart=t3d.quaternions.mat2quat(anchor[:3,:3]);qend=t3d.quaternions.mat2quat(goal_rotation)
    if np.dot(qstart,qend)<0:qend=-qend
    recorded=None
    if recorded_plan is not None:
        if (type(recorded_plan) is not dict or set(recorded_plan)!={'status','position','velocity'}
                or recorded_plan.get('status')!='Success'):raise ValueError('Invalid saved setdown path')
        recorded=np.asarray(recorded_plan.get('position'),dtype=float)
        saved_velocity=np.asarray(recorded_plan.get('velocity'),dtype=float)
        if (recorded.shape!=(frames,len(indices)) or saved_velocity.shape!=recorded.shape
                or not np.isfinite(recorded).all() or not np.isfinite(saved_velocity).all()):
            raise ValueError('Invalid saved setdown trajectory')
        if not np.allclose(recorded[0],q0[indices],atol=1e-6,rtol=0):raise ValueError('Saved setdown start differs from measured state')
    positions=[];q=q0.copy()
    fractions=np.r_[np.linspace(0,1,motion_frames),np.ones(frames-motion_frames)]
    for frame,u in enumerate(fractions):
        smooth=10*u**3-15*u**4+6*u**5
        desired=anchor.copy();desired[:3,3]+=smooth*delta
        quat=(1-smooth)*qstart+smooth*qend;quat/=np.linalg.norm(quat)
        desired[:3,:3]=t3d.quaternions.quat2mat(quat)
        if recorded is None and frame>=motion_frames:
            ok=True  # Hold the exact endpoint; no added displacement or new IK branch.
        elif recorded is None:
            q,ok,_=model.compute_inverse_kinematics(index,sapien.Pose(invroot@desired),q,mask,
                                                   eps=1e-7,max_iterations=200,dt=.5)
            q=np.asarray(q,dtype=float)
        else:q=q0.copy();q[indices]=recorded[frame];ok=True
        if not ok or q.shape!=q0.shape or not np.isfinite(q).all():raise ValueError('Local setdown IK failed')
        if not np.array_equal(q[mask==0],q0[mask==0]):raise ValueError('Local IK changed inactive joints')
        if np.max(abs(q[indices]-q0[indices]))>=.75:raise ValueError('Local IK changed branch')
        # Numerical tolerance is below the existing native-state precision;
        # the executor independently enforces the original physical limits.
        if np.any(q<limits[:,0]-1e-7) or np.any(q>limits[:,1]+1e-7):raise ValueError('Local IK outside joint limits')
        model.compute_forward_kinematics(q);actual=root@model.get_link_pose(index).to_transformation_matrix()
        error=np.linalg.norm(actual[:3,3]-desired[:3,3])
        turn=_rotation_error(actual[:3,:3],desired[:3,:3])
        if not np.isfinite(actual).all() or error>=.00002 or turn>=.0002:
            raise ValueError('Local Cartesian path left its translation corridor')
        positions.append(q[indices].copy())
    position=np.array(positions);position[0]=q0[indices]
    velocity=np.gradient(position,dt,axis=0);velocity[[0,-1]]=0.
    if feedback:velocity[motion_frames-1:]=0.
    if recorded is not None and not np.allclose(saved_velocity,velocity,atol=1e-6,rtol=0):
        raise ValueError('Saved setdown feedforward differs from its verified path')
    if physical_step!=task._sim_step or not np.array_equal(q0,art.get_qpos()):
        raise ValueError('Local planning modified the live scene')
    return dict(status='Success',position=position,velocity=velocity)
