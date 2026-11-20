"""Seed14's two nominal base endpoints; execution stays ordinary public qpos."""
from copy import deepcopy
import numpy as np
from panda_teacher_geometry import TeacherGeometry,annotate_final_descent


def annotate_local_base(script,seed):
    if seed!=2026111714:raise ValueError('Local base variant is scoped to original development seed14')
    result,proof=annotate_final_descent(script)
    for row in result:row.pop('_teacher_final_descent',None)
    end=proof[0]['position'];positions=[end-1,end];labels=['place_0:6595','place_0:6613']
    if end<1 or [result[p]['label'] for p in positions]!=labels:
        raise ValueError('Missing reviewed two-target nominal base boundary')
    candidates=[result[p] for p in positions]
    if (any(r.get('kind')!='move' or r.get('action_type')!='qpos' or 0 not in r.get('support_arms',[]) for r in candidates)
            or candidates[0]['action'][:7]!=candidates[1]['action'][:7]):
        raise ValueError('Nominal base reference endpoints differ from reviewed candidate')
    result_proof=[]
    for p,fraction in zip(positions,(.5,1.)):
        result[p].update(_teacher_final_descent=0,_teacher_nominal_fraction=fraction)
        result_proof.append(dict(index=0,position=p,label=result[p]['label'],fraction=fraction,release_label=proof[0]['release_label']))
    return result,result_proof


def nominal_base_target(obs,snapshot,fraction):
    if (fraction not in (.5,1.) or snapshot['index']!=0 or snapshot['arm']!='arm_0'
            or snapshot['object']!='block_0' or snapshot['support']!='table'
            or snapshot['sim_step']!=obs['sim_step'] or abs(snapshot['sim_time']-obs['sim_time'])>1e-9):
        raise ValueError('Invalid nominal base fraction or causal geometry identity')
    goal=np.asarray(obs['goal_xy_m'],float);obj=np.asarray(snapshot['object_matrix'],float)
    pose=np.asarray(obs['ee'][0],float);gap=float(snapshot['gap_m'])
    if (goal.shape!=(2,) or obj.shape!=(4,4) or pose.shape!=(7,)
            or not np.isfinite(np.r_[goal,obj.ravel(),pose,gap]).all() or not -.001<=gap<=.03
            or abs(np.linalg.norm(pose[3:])-1)>1e-6):raise ValueError('Invalid measured nominal base target')
    full=np.r_[goal-obj[:2,3],-max(0.,gap-.0002)]
    # Bound the full remaining goal before fractions; release feedback limits are unchanged.
    if np.linalg.norm(full[:2])>.005 or -full[2]>.02:raise ValueError('Outside reviewed nominal base neighborhood')
    if full[2]==0 and np.linalg.norm(full[:2])>1e-5:raise ValueError('No lateral nominal sweep at support contact')
    delta=full*fraction;target=pose.copy();target[:3]+=delta
    audit=dict(snapshot=deepcopy(snapshot),fraction=fraction,goal_xy_m=goal.tolist(),full_remaining_delta_m=full.tolist(),
               clearance_m=.0002,descent_m=float(-delta[2]),target_pose=target.tolist(),
               rule='fraction of current cube-center XY to public goal and cube-bottom to 0.0002m support gap')
    return target.tolist(),audit


def validate_nominal_chord(*,q_start,q_end,anchors,measured_anchor,object_matrix,delta,support_height):
    from envs.task_support.stack_blocks_triarm.stack_support import matrix,corners
    from envs.robot.triarm_contact_motion import _rotation_error
    q_start=np.asarray(q_start,float);q_end=np.asarray(q_end,float);anchors=np.asarray(anchors,float);delta=np.asarray(delta,float)
    measured_anchor=matrix(measured_anchor);object_matrix=matrix(object_matrix)
    if (q_start.shape!=(7,) or q_end.shape!=(7,) or delta.shape!=(3,) or anchors.ndim!=3
            or anchors.shape[1:]!=(4,4) or len(anchors)<2
            or not np.isfinite(np.r_[q_start,q_end,delta,anchors.ravel(),support_height]).all()
            or np.max(abs(q_end-q_start))>.05 or np.linalg.norm(delta[:2])>.005 or not -.02<=delta[2]<=0):
        raise ValueError('Local teacher endpoint is outside the nominal base neighborhood')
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


class LocalBaseGeometry(TeacherGeometry):
    def make(self,index,obs,original,fraction):
        if index!=0:raise ValueError('Only nominal base placement uses this local teacher IK')
        snapshot=self.read(index,obs)
        _,audit=nominal_base_target(obs,snapshot,fraction)
        t=self.task;entry=self.controller.entries[id(t.block_0.actor)];art=entry['art']
        q0=np.asarray(art.get_qpos(),float).copy();step=t._sim_step
        names=[j.get_name() for j in art.get_active_joints()]
        indices=[names.index(j.get_name()) for j in t.robot.left_arm_joints]
        if len(indices)!=7 or not np.allclose(q0[indices],obs['state'][:7],atol=1e-7,rtol=0):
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
        proof=validate_nominal_chord(q_start=q0[indices],q_end=q_end,anchors=anchors,measured_anchor=anchor,
                                   object_matrix=snapshot['object_matrix'],delta=delta,support_height=snapshot['height_m'])
        if step!=t._sim_step or not np.array_equal(q0,art.get_qpos()):raise ValueError('Teacher IK modified live state')
        # Recheck the same causal observation and support after read-only kinematics.
        if self.read(index,obs)!=snapshot:raise ValueError('Geometry changed during teacher planning')
        result=deepcopy(original);result['action_type']='qpos';result['action'][:7]=q_end.tolist()
        audit['kinematics']=dict(q_start=q0[indices].tolist(),q_end=q_end.tolist(),full_q_start=q0.tolist(),joint_indices=indices,
            root_matrix=root.tolist(),measured_anchor=anchor.tolist(),chord_anchors=np.asarray(anchors).tolist(),delta=delta.tolist(),
            ik_joint_samples=np.asarray(plan['position']).tolist(),chord_proof=proof,
            scope='local IK trajectory is NOT executed; only its endpoint enters the public qpos planner')
        return result,audit
