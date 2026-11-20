"""Task-local slow top setdown, with native FK rechecked before plan sealing."""
import numpy as np
import transforms3d as t3d
from envs.utils import ArmTag
from envs.robot.triarm_contact_motion import _rotation_error
from .two_layer import slow_transport

def expert_top_timing(task):
    return (getattr(task,'factory_task_version',None)=='factory-stack-v1'
            and getattr(task,'factory_phase',None)=='place_2'
            and not getattr(task,'_policy_contact_enabled',False)
            and not getattr(task,'eval_mode',False))


def retime_checked_setdown(task,e,target,plan,*,factor=4):
    if type(factor) is not int or factor not in (1,4) or (factor==1 and not expert_top_timing(task)):
        raise ValueError('Uncalibrated or out-of-scope top setdown timing')
    dt=float(task.scene.get_timestep())
    if (e['index']!=2 or e['side']!='third' or e['record'].state!='HELD'
            or e['support'].kind!='placement' or not np.isfinite(dt) or abs(dt-.004)>1e-9):
        raise ValueError('Slow setdown requires calibrated held third placement')
    current=np.asarray(task.get_arm_pose(ArmTag('arm_2')),dtype=float);target=np.asarray(target,dtype=float)
    if current.shape!=(7,) or target.shape!=(7,) or not np.isfinite(np.r_[current,target]).all():
        raise ValueError('Invalid slow setdown pose')
    if abs(np.linalg.norm(current[3:])-1)>1e-6 or abs(np.linalg.norm(target[3:])-1)>1e-6:
        raise ValueError('Invalid slow setdown quaternion')
    ra=t3d.quaternions.quat2mat(current[3:]);rb=t3d.quaternions.quat2mat(target[3:]);delta=target[:3]-current[:3]
    if (_rotation_error(ra,rb)>1e-6 or np.linalg.norm(delta[:2])>.005 or not -.09-1e-12<=delta[2]<0):
        raise ValueError('Slow setdown outside original translation envelope')
    source=np.asarray(plan['position'],dtype=float)
    if plan.get('status')!='Success' or source.shape!=(251,len(task.robot.third_arm_joints)):raise ValueError('Not the original nonfeedback setdown path')
    if factor==1:
        velocity=np.asarray(plan['velocity'],dtype=float)
        expected=np.gradient(source,dt,axis=0);expected[[0,-1]]=0.
        if velocity.shape!=source.shape or not np.isfinite(velocity).all() or not np.allclose(velocity,expected,atol=1e-6,rtol=0):
            raise ValueError('Original setdown velocity mismatch')
        result=dict(plan,position=source.copy(),velocity=velocity.copy())
    else:result=slow_transport(plan)
    path=result['position'];art=e['art'];q0=np.asarray(art.get_qpos(),dtype=float);step=task._sim_step
    joints=art.get_active_joints();names=[j.get_name() for j in joints]
    indices=[names.index(j.get_name()) for j in task.robot.third_arm_joints]
    limits=np.asarray(art.get_qlimits(),dtype=float)
    if (not indices or len(set(indices))!=len(indices) or q0.shape!=(len(joints),) or not np.isfinite(q0).all()
            or limits.shape!=(len(q0),2) or np.isnan(limits).any() or np.any(limits[:,0]>limits[:,1])
            or not np.allclose(source[0],q0[indices],atol=1e-6,rtol=0)):
        raise ValueError('Invalid slow setdown native start')
    links=art.get_links();index=next(i for i,l in enumerate(links) if l.name==e['anchor'].entity.name)
    root=np.asarray(links[0].pose.to_transformation_matrix());anchor=np.asarray(e['anchor'].entity.pose.to_transformation_matrix())
    qa=t3d.quaternions.mat2quat(anchor[:3,:3]);qb=t3d.quaternions.mat2quat(rb@ra.T@anchor[:3,:3])
    if np.dot(qa,qb)<0:qb=-qb
    model=art.create_pinocchio_model()
    for row,u in zip(path,np.linspace(0,1,len(path))):
        q=q0.copy();q[indices]=row
        if (np.max(abs(row-q0[indices]))>=.75 or np.any(q<limits[:,0]-1e-7) or np.any(q>limits[:,1]+1e-7)):
            raise ValueError('Slow setdown outside original joint/branch limits')
        smooth=10*u**3-15*u**4+6*u**5
        quat=(1-smooth)*qa+smooth*qb;quat/=np.linalg.norm(quat)
        model.compute_forward_kinematics(q);actual=root@model.get_link_pose(index).to_transformation_matrix()
        if (not np.isfinite(actual).all() or np.linalg.norm(actual[:3,3]-anchor[:3,3]-smooth*delta)>=.00002
                or _rotation_error(actual[:3,:3],t3d.quaternions.quat2mat(quat))>=.0002):
            raise ValueError('Retimed native setdown left original Cartesian corridor')
    if task._sim_step!=step or not np.array_equal(art.get_qpos(),q0):raise ValueError('Slow planning changed live scene')
    return result
