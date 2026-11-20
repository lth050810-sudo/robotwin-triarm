import contextlib
import copy
import io
import unittest
from types import SimpleNamespace
import numpy as np
from test_eval_bridge_observation import bridge, observation_fixture


class RecordingEnvironment:
    """Deterministic physics boundary; converters and both rollout loops are real."""
    def __init__(self, tri):
        self.robot_mode = 'tri_arm' if tri else 'dual_arm'
        self.tri = tri
        self.actions = []
        self.render_freq = 0
        self.eval_video_path = None
        self.step_lim = 2

    def setup_demo(self, **kwargs):
        self.take_action_cnt = 0
        self.eval_success = False
        self.obs = observation_fixture(self.tri)

    def set_instruction(self, instruction):
        self.instruction = instruction

    def get_instruction(self):
        return self.instruction

    def get_obs(self):
        return copy.deepcopy(self.obs)

    def take_action(self, action, action_type):
        self.actions.append((action.copy(), action_type))
        for index, side in enumerate(('left', 'right', 'arm_2') if self.tri else ('left', 'right')):
            self.obs['control_target'][side + '_gripper'] = float(action[index*7+6])
        self.take_action_cnt += 1

    def close_env(self, **kwargs):
        pass


class FixedClient:
    _robotwin_protocol = 'ws'

    def __init__(self, tri):
        self.side = 'arm_2' if tri else 'right'
        self.observations = []
        self.events = []

    def call(self, func_name, obs=None):
        self.events.append(func_name)
        if func_name == 'update_obs':
            self.observations.append(obs)
        if func_name == 'get_action':
            return {'actions': [{self.side + '_gripper': .25}, {'left_gripper': .5}]}


class EvalBridgeRolloutTest(unittest.TestCase):
    def test_rejected_chunk_is_discarded_and_abort_overrides_stale_success(self):
        for abort in (False, True):
            for batch in (False, True):
                with self.subTest(abort=abort,batch=batch):
                    class Rejected(RecordingEnvironment):
                        def setup_demo(self, **kw):
                            super().setup_demo(**kw); self.safety_abort=False
                        def take_action(self, action, action_type):
                            self.actions.append((action.copy(),action_type)); self.take_action_cnt+=1
                            self.safety_abort=abort; self.eval_success=abort
                            self.last_action_result=dict(success=False,reason='COLLISION',safety_abort=abort)
                            return False
                    env=Rejected(True); client=FixedClient(True)
                    args=dict(task_name='fixture',policy_name='fixed',task_config='fixture',ckpt_setting='none',
                              clear_cache_freq=10,render_freq=0,eval_video_log=False)
                    with contextlib.redirect_stdout(io.StringIO()):
                        if batch:
                            counter=SimpleNamespace(value=0,get_lock=contextlib.nullcontext)
                            result=bridge.run_one_batch_episode(0,0,0,'fixture',env,args,client,
                                action_type='joint',frequency=30,expert_check=False,video_size=None,
                                instruction_type=None,test_num=1,episode_counter=counter)
                            self.assertFalse(result['success'])
                        else:
                            self.assertEqual(bridge.eval_remote_policy('fixture',env,args,client,0,
                                usr_args={'expert_check':False},test_num=1,instruction_type=None),(1,0))
                    self.assertEqual(len(env.actions),1 if abort else 2)
                    self.assertEqual(client.events.count('get_action'),1 if abort else 2)
                    if not abort:
                        self.assertEqual(client.observations[-1]['additional_info']['action_feedback']['reason'],'COLLISION')

    def exercise(self, tri, batch):
        env, client = RecordingEnvironment(tri), FixedClient(tri)
        args = dict(task_name='fixture', policy_name='fixed', task_config='fixture', ckpt_setting='none',
                    clear_cache_freq=10, render_freq=0, eval_video_log=False)
        with contextlib.redirect_stdout(io.StringIO()):
            if batch:
                counter = SimpleNamespace(value=0, get_lock=contextlib.nullcontext)
                result = bridge.run_one_batch_episode(0,0,0,'fixture',env,args,client,
                    action_type='joint',frequency=30,expert_check=False,video_size=None,
                    instruction_type=None,test_num=1,episode_counter=counter)
                self.assertEqual(result['type'],'episode_done')
                self.assertFalse(result['success'])
            else:
                self.assertEqual(bridge.eval_remote_policy('fixture',env,args,client,0,
                    usr_args={'expert_check':False},test_num=1,instruction_type=None),(1,0))
        self.assertEqual(len(env.actions),2)
        self.assertEqual(len(client.observations),2)
        self.assertEqual(env.actions[0][0].shape,(21 if tri else 14,))
        self.assertEqual(env.actions[1][1],'qpos')
        self.assertAlmostEqual(env.actions[1][0][-1],.25)  # Updated target held within same chunk.
        self.assertAlmostEqual(env.actions[1][0][6],.5)
        np.testing.assert_allclose(client.observations[0]['state']['left_arm_joint_state'],[.1]*6)
        self.assertIn('prepare_case',client.events)
        self.assertIn('reset',client.events)
        self.assertIn('trial_end',client.events)
        if tri:
            self.assertIn('arm_2_joint_state',client.observations[0]['state'])
            self.assertIn('cam_third_wrist',client.observations[0]['vision'])

    def test_single_rollout_dual_and_tri_refreshes_observation_between_chunk_actions(self):
        for tri in (False, True):
            with self.subTest(tri=tri):
                self.exercise(tri,False)

    def test_batch_episode_dual_and_tri_use_same_bridge_contract(self):
        for tri in (False, True):
            with self.subTest(tri=tri):
                self.exercise(tri,True)


if __name__ == '__main__':
    unittest.main()
