import copy,unittest
import numpy as np
from local_top_audit import check_local_top_record

def fixture():
    poses=[np.eye(4).tolist() for _ in range(3)]
    for i,z in enumerate((.765,.815,.86625)):poses[i][2][3]=z
    anchor=np.eye(4);anchor[2,3]=1.
    def fk(q):
        result=anchor.copy();result[2,3]+=q[0];return result
    q0=np.zeros(7);end=q0.copy();end[0]=-.00105
    anchors=np.array([fk(u*end) for u in np.linspace(0,1,201)])
    sample=dict(step=40,bottom_m=.84125,height_m=.84)
    frame=dict(step=40,poses=poses,samples=[None,None,dict(state='HELD',anchor_matrix=anchor.tolist(),support_sample=sample)],
               arm_feedback=[None,None,dict(qpos=[0.]*9,tracking=dict(measured=[0.]*7))])
    obs=dict(ee=[[0.,0.,1.,1.,0.,0.,0.]]*3,state=[0.]*24,
             contact=dict(states={'arm_0':'FREE','arm_1':'FREE','arm_2':'HELD'},gripper_targets={'arm_2':.5}))
    template=dict(kind='move',action_type='qpos',action=[0.]*24,holding=[],support_arms=[0,1,2],label='place_2:11493',_teacher_final_descent=2)
    original=copy.deepcopy(template)
    for k in ('support_arms','label','_teacher_final_descent'):original.pop(k)
    payload=copy.deepcopy(original);payload['action'][16:23]=end.tolist();payload['action'][23]=.5
    payload['holding']=[dict(arm='arm_2',object='block_2',support='block_1')]
    row=dict(index=7,positive_label=True,payload=payload,observation_step=40,observation_time=.16,capability_before=dict(episode_generation='g',next_sequence=7))
    snapshot=dict(index=2,arm='arm_2',object='block_2',support='block_1',request_index=7,sequence=7,episode_generation='g',sim_step=40,sim_time=.16,
                  gap_m=.00125,bottom_m=.84125,height_m=.84,object_matrix=poses[2],support_matrix=poses[1])
    k=dict(q_start=q0.tolist(),q_end=end.tolist(),full_q_start=[0.]*9,joint_indices=list(range(7)),measured_anchor=anchor.tolist(),
           chord_anchors=anchors.tolist(),delta=[0.,0.,-.00105],ik_joint_samples=(np.linspace(0,1,251)[:,None]*end).tolist())
    audit=dict(index=7,label=template['label'],snapshot=snapshot,original_candidate=original,public_payload=payload,descent_m=.00105,
               clearance_m=.0002,target_pose=[0.,0.,.99895,1.,0.,0.,0.],kinematics=k)
    return audit,template,row,obs,frame,fk

class LocalTopAuditTests(unittest.TestCase):
    def test_local_endpoint_and_private_fk_match_independent_fk(self):
        proof=check_local_top_record(*fixture());self.assertTrue(proof['passed'])
        self.assertAlmostEqual(proof['minimum_predicted_gap_m'],.0002)
    def test_fabricated_fk_samples_cannot_pass_saved_endpoint_only(self):
        args=list(fixture());args[0]['kinematics']['chord_anchors'][100][2][3]+=.02
        with self.assertRaises(ValueError):check_local_top_record(*args)
    def test_wrong_measured_joints_or_endpoint_payload_rejected(self):
        args=list(fixture());args[3]['state'][16]=.01
        with self.assertRaises(ValueError):check_local_top_record(*args)
        args=list(fixture());args[2]['payload']['action'][16]-=.001
        with self.assertRaises(ValueError):check_local_top_record(*args)
    def test_wrong_model_or_ik_endpoint_rejected(self):
        args=list(fixture());args[0]['kinematics']['ik_joint_samples'][-1][0]-=.001
        with self.assertRaises(ValueError):check_local_top_record(*args)
    def test_physical_joint_frame_must_match_private_and_public_start(self):
        for field in ('full','ordered'):
            args=list(fixture())
            if field=='full':args[4]['arm_feedback'][2]['qpos'][1]=.01
            else:args[4]['arm_feedback'][2]['tracking']['measured'][1]=.01
            with self.assertRaises(ValueError):check_local_top_record(*args)
        args=list(fixture());fk=args[-1]
        def wrong(q):
            result=fk(q);result[0,3]+=.002;return result
        args[-1]=wrong
        with self.assertRaises(ValueError):check_local_top_record(*args)

if __name__=='__main__':unittest.main()
