import copy,unittest
from tri_panda_policy_script import build_script
from envs.task_support.stack_blocks_triarm.policy_protocol import parse_packet

class FixedScriptTests(unittest.TestCase):
    def test_reference_requires_exact_runtime_config_and_assets(self):
        import tri_panda_policy_script as module
        from scripts.robot_identity import MESH_FILES
        validate=getattr(module,'validate_reference_identity',None)
        self.assertIsNotNone(validate)
        meta=dict(version=2,embodiment='franka_panda_triarm',arm_ids=['arm_0','arm_1','arm_2'],arm_joint_dims=[7,7,7],
                  joint_names=[[f'panda_joint{i}' for i in range(1,8)]]*3,joint_action_dim=24,joint_action_type='qpos',
                  ee_state_semantics='measured_pose_not_command',config_sha256='0'*64,
                  asset_sha256={k:'0'*64 for k in MESH_FILES|{'panda.urdf','panda.srdf','collision_franka.yml','curobo_tmp.yml','config.yml'}})
        result=dict(resolved_config=dict(robot_metadata=copy.deepcopy(meta)))
        validate(result,meta)
        for field in ('config','mesh','version'):
            wrong=copy.deepcopy(result)
            if field=='config':wrong['resolved_config']['robot_metadata']['config_sha256']='1'*64
            elif field=='mesh':wrong['resolved_config']['robot_metadata']['asset_sha256']['panda.urdf']='1'*64
            else:wrong['resolved_config']['robot_metadata']['version']=1
            with self.subTest(field=field),self.assertRaises(ValueError):validate(wrong,meta)

    def fixture(self):
        result=dict(finalized=True,full_task_passed=True,resolved_config={'robot_metadata':{'embodiment':'franka_panda_triarm'}},
                    stages=[dict(label='all_grasped',step=10)],contact_events=[])
        rows=[dict(step=i,phase=phase,control_keys=[],
            arm_feedback=[dict(tracking={'target':[arm+j/100 for j in range(7)]}) for arm in range(3)],
            jaws=[dict(targets=[.04,.04]) for arm in range(3)])
            for i,phase in enumerate(['preopening','approach_0','approach_1','approach_2','open_centering'])]
        return rows,result
    def test_seventh_joint_and_grip_reach_v2_in_correct_order(self):
        rows,result=self.fixture();script,_=build_script(rows,result,stage='grasp')
        for seq,p in enumerate(script):
            p=dict(p);p.pop('label');p.update(protocol='policy_contact_v2',embodiment='franka_panda_triarm',
                arm_joint_dims=[7,7,7],episode_generation='e',sequence=seq)
            parse_packet(p,generation='e',sequence=seq)
        action=script[0]['action'];self.assertEqual(action[6],.06);self.assertEqual(action[14],1.06)
        self.assertEqual(action[22],2.06);self.assertEqual(action[7::8],[1.,1.,1.])
    def test_old_reference_layout_and_unfinished_run_rejected(self):
        for change in ('old_layout','failed','model','nonfinite'):
            rows,result=self.fixture()
            if change=='old_layout':rows[0]['arm_feedback'][2]['tracking']['target'].pop()
            elif change=='failed':result['full_task_passed']=False
            elif change=='model':result['resolved_config']['robot_metadata']['embodiment']='mixed'
            else:rows[0]['arm_feedback'][0]['tracking']['target'][0]=float('nan')
            with self.subTest(change=change),self.assertRaises(ValueError):build_script(rows,result,stage='grasp')
    def test_full_mode_requires_all_releases_and_final_withdrawal(self):
        rows,result=self.fixture()
        with self.assertRaises(ValueError):build_script(rows,result,stage='full')

if __name__=='__main__':unittest.main()
