"""Task-local 0.02 rad world-yaw wrist reserve before parallel setdown.

No joint-limit clipping, changed limits, physics steps or live pose writes.
Normal execution and held-object collision/contact checks remain mandatory.
"""
import numpy as np
import transforms3d as t3d
from .triarm_contact import _local_plan_digest
from .triarm_contact_motion import _rotation_error

def plan_alignment(task,entry,*,recorded=None):
    import sapien
    if entry['side']!='third' or entry['record'].state!='HELD' or entry['support'].kind!='placement':
        raise ValueError('Alignment requires held third-arm placement')
    dt=float(task.scene.get_timestep())
    if not np.isfinite(dt) or abs(dt-.004)>1e-9:raise ValueError('Uncalibrated alignment timestep')
    art=entry['art'];q0=np.asarray(art.get_qpos(),dtype=float);step=task._sim_step
    joints=list(art.get_active_joints());indices=[joints.index(j) for j in task.robot.third_arm_joints]
    limits=np.asarray(art.get_qlimits(),dtype=float)
    if len(indices)!=6 or len(set(indices))!=6 or q0.shape!=(len(joints),) or not np.isfinite(q0).all() or limits.shape!=(len(joints),2) or np.isnan(limits).any():
        raise ValueError('Invalid alignment joints')
    mask=np.zeros(len(joints),dtype=np.int32);mask[indices]=1
    links=art.get_links();index=next(i for i,l in enumerate(links) if l.get_name()==entry['anchor'].entity.get_name())
    root=np.asarray(links[0].pose.to_transformation_matrix(),dtype=float);invroot=np.linalg.inv(root)
    anchor=np.asarray(entry['anchor'].entity.pose.to_transformation_matrix(),dtype=float)
    model=art.create_pinocchio_model();model.compute_forward_kinematics(q0)
    if not np.allclose(root@model.get_link_pose(index).to_transformation_matrix(),anchor,atol=2e-6,rtol=0):raise ValueError('Alignment FK disagrees with scene')
    if recorded is not None:
        _local_plan_digest(recorded)
        if np.asarray(recorded['position']).shape!=(251,6) or not np.allclose(recorded['position'][0],q0[indices],atol=1e-6,rtol=0):raise ValueError('Saved alignment start/shape mismatch')
    q=q0.copy();positions=[]
    for i,u in enumerate(np.linspace(0,1,251)):
        smooth=10*u**3-15*u**4+6*u**5;desired=anchor.copy()
        desired[:3,:3]=t3d.axangles.axangle2mat([0,0,1],.02*smooth)@anchor[:3,:3]
        if recorded is None:q,ok,_=model.compute_inverse_kinematics(index,sapien.Pose(invroot@desired),q,mask,eps=1e-7,max_iterations=200,dt=.5)
        else:q=q0.copy();q[indices]=recorded['position'][i];ok=True
        q=np.asarray(q,dtype=float)
        if not ok or q.shape!=q0.shape or not np.isfinite(q).all() or not np.array_equal(q[mask==0],q0[mask==0]):raise ValueError('Invalid alignment IK')
        if np.max(abs(q[indices]-q0[indices]))>=.75:raise ValueError('Alignment IK branch changed')
        if np.any(q<limits[:,0]-1e-7) or np.any(q>limits[:,1]+1e-7):raise ValueError('Alignment exceeds original joint limits')
        model.compute_forward_kinematics(q);actual=root@model.get_link_pose(index).to_transformation_matrix()
        if not np.isfinite(actual).all() or np.linalg.norm(actual[:3,3]-desired[:3,3])>=.00002 or _rotation_error(actual[:3,:3],desired[:3,:3])>=.0002:
            raise ValueError('Alignment leaves native Cartesian corridor')
        positions.append(q[indices].copy())
    position=np.array(positions);position[0]=q0[indices];velocity=np.gradient(position,dt,axis=0);velocity[[0,-1]]=0
    if recorded is not None and not np.allclose(recorded['velocity'],velocity,atol=1e-6,rtol=0):raise ValueError('Saved alignment velocity mismatch')
    if task._sim_step!=step or not np.array_equal(q0,art.get_qpos()):raise ValueError('Alignment planning changed live scene')
    return dict(status='Success',position=position,velocity=velocity)
