"""Teacher-only local IK endpoint; execution stays an ordinary public qpos move."""
from copy import deepcopy
import numpy as np
from panda_teacher_geometry import TeacherGeometry,annotate_final_descent,final_descent


def annotate_local_top(script,seed):
    if seed!=2026111710:raise ValueError('Local top variant is scoped to original development seed10')
    result,proof=annotate_final_descent(script)
    for row in result:
        if row.get('_teacher_final_descent') in (0,1):row.pop('_teacher_final_descent')
    return result,[p for p in proof if p['index']==2]


def validate_joint_chord(*,q_start,q_end,anchors,measured_anchor,object_matrix,delta,support_height):
    from envs.task_support.stack_blocks_triarm.stack_support import matrix,corners
    from envs.robot.triarm_contact_motion import _rotation_error
    q_start=np.asarray(q_start,float);q_end=np.asarray(q_end,float);anchors=np.asarray(anchors,float);delta=np.asarray(delta,float)
    measured_anchor=matrix(measured_anchor);object_matrix=matrix(object_matrix)
    if (q_start.shape!=(7,) or q_end.shape!=(7,) or delta.shape!=(3,) or anchors.ndim!=3
            or anchors.shape[1:]!=(4,4) or len(anchors)<2
            or not np.isfinite(np.r_[q_start,q_end,delta,anchors.ravel(),support_height]).all()
            or np.max(abs(q_end-q_start))>.05 or np.linalg.norm(delta[:2])>1e-12 or not -.003<=delta[2]<=0):
        raise ValueError('Local teacher endpoint is not a finite nearby vertical correction')
    for pose in anchors:matrix(pose)
    if not np.allclose(anchors[0],measured_anchor,atol=2e-6,rtol=0):raise ValueError('Chord FK start differs from live anchor')
    expected=measured_anchor[:3,3]+np.linspace(0,1,len(anchors))[:,None]*delta
    errors=np.linalg.norm(anchors[:,:3,3]-expected,axis=1)
    turns=np.array([_rotation_error(a[:3,:3],measured_anchor[:3,:3]) for a in anchors])
    relative=np.linalg.inv(measured_anchor)@object_matrix
    objects=anchors@relative
    gaps=np.array([float(corners(m)[:,2].min()-support_height) for m in objects])
    initial_gap=float(corners(object_matrix)[:,2].min()-support_height)
    floor=min(.0001,initial_gap)
    upward=np.max(objects[:,2,3]-objects[0,2,3])
    if (errors.max()> .00005 or errors[-1]>.00002 or turns.max()>.0003
            or gaps.min()<floor-1e-9 or initial_gap<-.001 or upward>.00002):
        raise ValueError('Local joint chord leaves the conservative translation/support corridor')
    return dict(maximum_joint_change_rad=float(np.max(abs(q_end-q_start))),maximum_translation_error_m=float(errors.max()),
                endpoint_translation_error_m=float(errors[-1]),maximum_rotation_error_rad=float(turns.max()),
                minimum_predicted_gap_m=float(gaps.min()),maximum_predicted_upward_m=float(upward),
                samples=len(anchors),scope='fixed-grasp FK prediction only; native preflight and physical checks remain mandatory')


class LocalTopGeometry(TeacherGeometry):
    def make(self,index,obs,original):
        if index!=2:raise ValueError('Only final top placement uses local teacher IK')
        snapshot=self.read(index,obs)
        _,audit=final_descent(index,obs,snapshot)
        t=self.task;entry=self.controller.entries[id(t.block_2.actor)];art=entry['art']
        q0=np.asarray(art.get_qpos(),float).copy();step=t._sim_step
        names=[j.get_name() for j in art.get_active_joints()]
        indices=[names.index(j.get_name()) for j in t.robot.third_arm_joints]
        if len(indices)!=7 or not np.allclose(q0[indices],obs['state'][16:23],atol=1e-7,rtol=0):
            raise ValueError('Local teacher IK differs from public measured arm joints')
        target=np.asarray(audit['target_pose'],float);delta=target[:3]-np.asarray(obs['ee'][index][:3],float)
        if audit['descent_m']>0:
            from envs.robot.triarm_contact_motion import plan_setdown
            plan=plan_setdown(t,entry,target,feedback=False,recorded_plan=None)
            q_end=np.asarray(plan['position'][-1],float)
        else:
            q_end=q0[indices].copy();plan=dict(status='Success',position=np.array([q_end]))
        if not np.allclose(plan['position'][0],q0[indices],atol=1e-7,rtol=0):raise ValueError('Local IK start changed')
        links=art.get_links();link_index=next(i for i,l in enumerate(links) if l.get_name()==entry['anchor'].entity.get_name())
        root=np.asarray(links[0].pose.to_transformation_matrix(),float)
        anchor=np.asarray(entry['anchor'].entity.pose.to_transformation_matrix(),float)
        model=art.create_pinocchio_model();anchors=[]
        for u in np.linspace(0,1,201):
            q=q0.copy();q[indices]=(1-u)*q0[indices]+u*q_end
            model.compute_forward_kinematics(q)
            anchors.append(root@model.get_link_pose(link_index).to_transformation_matrix())
        proof=validate_joint_chord(q_start=q0[indices],q_end=q_end,anchors=anchors,measured_anchor=anchor,
                                   object_matrix=snapshot['object_matrix'],delta=delta,support_height=snapshot['height_m'])
        if step!=t._sim_step or not np.array_equal(q0,art.get_qpos()):raise ValueError('Teacher IK modified live state')
        # Recheck the same causal observation and support after read-only kinematics.
        if self.read(index,obs)!=snapshot:raise ValueError('Geometry changed during teacher planning')
        result=deepcopy(original);result['action_type']='qpos';result['action'][16:23]=q_end.tolist()
        audit['kinematics']=dict(q_start=q0[indices].tolist(),q_end=q_end.tolist(),full_q_start=q0.tolist(),joint_indices=indices,
            root_matrix=root.tolist(),measured_anchor=anchor.tolist(),chord_anchors=np.asarray(anchors).tolist(),delta=delta.tolist(),
            ik_joint_samples=np.asarray(plan['position']).tolist(),chord_proof=proof,
            scope='local IK trajectory is NOT executed; only its endpoint enters the public qpos planner')
        return result,audit
