import copy,unittest
from types import SimpleNamespace
import numpy as np
from test_eval_bridge_observation import bridge,observation_fixture
from tri_panda_policy_approach import ApproachBudget,make_settle_packets


class PolicySettleTests(unittest.TestCase):
    def test_adjustment_uses_server_precision_reference_without_widening_limits(self):
        from envs.task_support.stack_blocks_triarm.release_budget import ReleaseBudget
        live=[-.00024105780436559695,-.07978179802880951,.9127520911019855,
              .7080784191050531,-.00044671101303497536,.7061336642430718,.0000327049432139736]
        wire=np.asarray(live,dtype=np.float32).astype(float).tolist()
        state={side+'_ee_pose':list(wire) for side in ('left','right','arm_2')}
        before=copy.deepcopy(state)
        cap=dict(arm='arm_0',reference_pose=list(live),current_ee_poses={side:list(live) for side in ('left','right','arm_2')})
        feedback=dict(accepted=False,safety_abort=False,executed_steps=0,
            reason='Release needs client approach: gap_m=0.0013',sim_time=0.,policy_contact=dict(release_adjustment=cap))
        packet=ApproachBudget().make(0,feedback,state)
        self.assertEqual(packet['action'][:2],live[:2])
        ReleaseBudget(live,step=0,dt=.004).begin(packet['action'][:7],live,step=0)
        self.assertEqual(state,before)
        cap['arm']='arm_1'
        with self.assertRaises(ValueError):ApproachBudget().make(0,feedback,state)

    def test_opted_in_bridge_exposes_separate_snapshot_of_applied_targets(self):
        raw=observation_fixture();task=SimpleNamespace(robot_mode='tri_arm',get_policy_contact_info=lambda:dict(protocol='policy_contact_v2'))
        out=bridge.robotwin_obs_to_xpolicylab(raw,task_env=task)
        np.testing.assert_array_equal(out['additional_info']['control_target']['left_arm'],raw['control_target']['left_arm'])
        self.assertFalse(np.array_equal(out['state']['left_arm_joint_state'],out['additional_info']['control_target']['left_arm']))
        out['additional_info']['control_target']['left_arm'][0]=99
        self.assertNotEqual(raw['control_target']['left_arm'][0],99)
        self.assertNotIn('control_target',bridge.robotwin_obs_to_xpolicylab(raw)['additional_info'])
        self.assertNotIn('control_target',bridge.robotwin_obs_to_xpolicylab(observation_fixture(legacy=True),task_env=task)['additional_info'])

    def test_settle_commands_hold_applied_targets_not_measured_pose_or_expert(self):
        targets={f'arm_{i}':[i+.01*j for j in range(7)] for i in range(3)}
        targets.update({f'arm_{i}_gripper':.6 for i in range(3)})
        before=copy.deepcopy(targets);packets=make_settle_packets(dict(control_target=targets),0,1)
        self.assertEqual(len(packets),2)
        for p in packets:
            self.assertEqual(p['action_type'],'qpos');self.assertEqual(p['support_arms'],[0])
            self.assertEqual(p['action'],sum((before[f'arm_{i}']+[.6] for i in range(3)),[]))
        packets[0]['action'][0]=99;self.assertEqual(targets,before);self.assertNotEqual(packets[1]['action'][0],99)
        with self.assertRaises(ValueError):make_settle_packets({},0,1)

    def test_settling_consumes_original_total_attempt_frame_and_time_budget(self):
        b=ApproachBudget();b.used[0]=dict(start=0.,attempt_frames=0)
        for n in (105,50,50):b.observe(0,dict(executed_steps=n,sim_time=.004*(105+50+50)))
        with self.assertRaises(ValueError):b.observe(0,dict(executed_steps=50,sim_time=1.02))
        b.used[0]=dict(start=0.,attempt_frames=0)
        with self.assertRaises(ValueError):b.observe(0,dict(executed_steps=1,sim_time=6.01))


if __name__=='__main__':unittest.main()
