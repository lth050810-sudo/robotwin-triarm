import copy,unittest
import numpy as np
from geometry_audit import check_geometry_record

class GeometryAuditTests(unittest.TestCase):
    def fixture(self):
        index=1;poses=[np.eye(4).tolist() for _ in range(3)]
        poses[0][2][3]=.765
        poses[1][2][3]=.817
        sample=dict(step=40,bottom_m=.792,height_m=.79)
        trace=dict(step=40,poses=poses,samples=[None,dict(state='HELD',support_sample=sample),None])
        obs=dict(ee=[[0.,0.,1.,1.,0.,0.,0.]]*3,contact=dict(states={'arm_0':'FREE','arm_1':'HELD','arm_2':'HELD'},gripper_targets={'arm_1':.4,'arm_2':.5}))
        template=dict(kind='move',action_type='qpos',action=[0.]*24,holding=[],support_arms=[0,1],label='place_1:90',_teacher_final_descent=1)
        original=copy.deepcopy(template)
        for k in ('support_arms','label','_teacher_final_descent'):original.pop(k)
        action=[]
        for i in range(3):action.extend([0.,0.,.9982 if i==1 else 1.,1.,0.,0.,0.,0. if i==0 else obs['contact']['gripper_targets'][f'arm_{i}']])
        payload=dict(kind='move',action_type='ee',action=action,holding=[dict(arm='arm_1',object='block_1',support='block_0'),dict(arm='arm_2',object='block_2')])
        row=dict(index=7,positive_label=True,payload=payload,observation_step=40,observation_time=.16,capability_before=dict(episode_generation='g',next_sequence=7))
        snapshot=dict(index=1,arm='arm_1',object='block_1',support='block_0',request_index=7,sequence=7,episode_generation='g',sim_step=40,sim_time=.16,
                      gap_m=.002,bottom_m=.792,height_m=.79,object_matrix=poses[1],support_matrix=poses[0])
        audit=dict(index=7,label=template['label'],snapshot=snapshot,original_candidate=original,public_payload=payload,descent_m=.0018,clearance_m=.0002,target_pose=action[8:15])
        return audit,template,row,obs,trace
    def test_actual_public_action_matches_geometry_and_pre_action_frame(self):
        self.assertTrue(check_geometry_record(*self.fixture()))
    def test_tampered_gap_pose_clock_or_sequence_rejected(self):
        for field,value in [('gap_m',.003),('object_matrix',np.eye(4).tolist()),('sim_step',39),('sequence',6)]:
            args=list(self.fixture());args[0]['snapshot'][field]=value
            with self.assertRaises(ValueError):check_geometry_record(*args)
    def test_changed_action_or_reference_candidate_rejected(self):
        args=list(self.fixture());args[2]['payload']['action'][10]-=.001
        with self.assertRaises(ValueError):check_geometry_record(*args)
    def test_consistently_wrong_sample_and_snapshot_must_match_actual_pose(self):
        args=list(self.fixture())
        for key in ('bottom_m','height_m'):
            args[0]['snapshot'][key]+=.001
            args[4]['samples'][1]['support_sample'][key]+=.001
        with self.assertRaises(ValueError):check_geometry_record(*args)
        args=list(self.fixture());args[0]['original_candidate']['action'][0]=4.
        with self.assertRaises(ValueError):check_geometry_record(*args)
    def test_rejected_or_wrong_support_frame_cannot_be_accepted(self):
        args=list(self.fixture());args[2]['positive_label']=False
        with self.assertRaises(ValueError):check_geometry_record(*args)
        args=list(self.fixture());args[4]['samples'][1]['support_sample']['height_m']+=.001
        with self.assertRaises(ValueError):check_geometry_record(*args)

if __name__=='__main__':unittest.main()
