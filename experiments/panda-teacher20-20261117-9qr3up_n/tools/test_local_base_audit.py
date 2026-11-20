import copy,unittest
import numpy as np
from local_base_audit import check_local_base_record

def fixture(fraction=.5,gap=.015,xy=(.003,-.002)):
    poses=[np.eye(4).tolist() for _ in range(3)];poses[0][0][3]=xy[0];poses[0][1][3]=xy[1];poses[0][2][3]=.765+gap
    anchor=np.eye(4);anchor[2,3]=1.
    def fk(q):
        result=anchor.copy();result[:3,3]+=q[:3];return result
    full=np.array([-xy[0],-xy[1],-max(0.,gap-.0002)]);delta=full*fraction
    q0=np.zeros(7);end=q0.copy();end[:3]=delta
    anchors=np.array([fk(u*end) for u in np.linspace(0,1,201)])
    sample=dict(step=40,bottom_m=.74+gap,height_m=.74)
    frame=dict(step=40,poses=poses,samples=[dict(state='HELD',anchor_matrix=anchor.tolist(),support_sample=sample),None,None],
               arm_feedback=[dict(qpos=[0.]*9,tracking=dict(measured=[0.]*7)),None,None])
    obs=dict(goal_xy_m=[0.,0.],ee=[[0.,0.,1.,1.,0.,0.,0.]]*3,state=[0.]*24,
             contact=dict(states={'arm_0':'HELD','arm_1':'FREE','arm_2':'FREE'},gripper_targets={'arm_0':.5}))
    template=dict(kind='move',action_type='qpos',action=[0.]*24,holding=[],support_arms=[0],
                  label='place_0:6595' if fraction==.5 else 'place_0:6613',_teacher_final_descent=0,_teacher_nominal_fraction=fraction)
    original=copy.deepcopy(template)
    for k in ('support_arms','label','_teacher_final_descent','_teacher_nominal_fraction'):original.pop(k)
    payload=copy.deepcopy(original);payload['action'][:7]=end.tolist();payload['action'][7]=.5
    payload['holding']=[dict(arm='arm_0',object='block_0',support='table')]
    row=dict(index=41,positive_label=True,payload=payload,observation_step=40,observation_time=.16,capability_before=dict(episode_generation='g',next_sequence=41))
    snapshot=dict(index=0,arm='arm_0',object='block_0',support='table',request_index=41,sequence=41,episode_generation='g',sim_step=40,sim_time=.16,
                  gap_m=gap,bottom_m=.74+gap,height_m=.74,object_matrix=poses[0],support_matrix=None)
    k=dict(q_start=q0.tolist(),q_end=end.tolist(),full_q_start=[0.]*9,joint_indices=list(range(7)),measured_anchor=anchor.tolist(),
           chord_anchors=anchors.tolist(),delta=delta.tolist(),ik_joint_samples=(np.linspace(0,1,251)[:,None]*end).tolist())
    audit=dict(index=41,label=template['label'],snapshot=snapshot,original_candidate=original,public_payload=payload,descent_m=float(-delta[2]),
               clearance_m=.0002,target_pose=(np.asarray(obs['ee'][0])+np.r_[delta,[0.]*4]).tolist(),kinematics=k,
               fraction=fraction,goal_xy_m=[0.,0.],full_remaining_delta_m=full.tolist())
    return audit,template,row,obs,frame,fk,[0.,0.]

class LocalBaseAuditTests(unittest.TestCase):
    def test_consistent_wrong_public_and_private_goal_cannot_redefine_frozen_layout(self):
        args=list(fixture())
        args[-1]=[.001,0.]
        with self.assertRaises(ValueError):check_local_base_record(*args)
    def test_each_fraction_is_bound_to_current_state_and_goal(self):
        for fraction,gap,xy in ((.5,.015,(.003,-.002)),(1.,.008,(.0018,-.0012))):
            self.assertTrue(check_local_base_record(*fixture(fraction,gap,xy))['passed'])
    def test_full_goal_bounds_cannot_be_hidden_by_half_fraction(self):
        with self.assertRaises(ValueError):check_local_base_record(*fixture(.5,.025,(0.,0.)))
        with self.assertRaises(ValueError):check_local_base_record(*fixture(.5,.015,(.006,0.)))
    def test_goal_fraction_or_physical_joints_tamper_rejected(self):
        for change in ('goal','fraction','joints'):
            args=list(fixture())
            if change=='goal':args[3]['goal_xy_m'][0]+=.001
            elif change=='fraction':args[0]['fraction']=1.
            else:args[4]['arm_feedback'][0]['qpos'][1]=.01
            with self.assertRaises(ValueError):check_local_base_record(*args)
    def test_saved_fk_must_match_independent_urdf_and_actual_action(self):
        args=list(fixture());args[0]['kinematics']['chord_anchors'][100][2][3]+=.02
        with self.assertRaises(ValueError):check_local_base_record(*args)
        args=list(fixture());args[2]['payload']['action'][0]-=.001
        with self.assertRaises(ValueError):check_local_base_record(*args)

if __name__=='__main__':unittest.main()
