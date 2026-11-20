import unittest
from types import SimpleNamespace
from test_eval_bridge_observation import bridge, observation_fixture


class BridgeTests(unittest.TestCase):
    def dispatch(self,*args,**kw):
        fn=getattr(bridge,'execute_policy_action',None)
        self.assertIsNotNone(fn,'Missing explicit packet dispatch')
        return fn(*args,**kw)

    def test_packet_reaches_only_opted_in_environment(self):
        calls=[];packet={'protocol':'policy_contact_v2'}
        task=SimpleNamespace(get_policy_contact_info=lambda:dict(protocol='policy_contact_v2'),
            take_action=lambda action,**kw:calls.append(action) or True)
        self.assertTrue(self.dispatch(task,packet,action_type='joint',current_observation={}))
        self.assertEqual(calls,[packet])
        task.get_policy_contact_info=lambda:None
        with self.assertRaises(ValueError):self.dispatch(task,packet,action_type='joint',current_observation={})
        self.assertEqual(len(calls),1)

    def test_observation_exposes_generation_and_sequence(self):
        task=SimpleNamespace(robot_mode='tri_arm',last_action_result={},safety_abort=False,
            get_policy_contact_info=lambda:dict(protocol='policy_contact_v2',episode_generation='new',next_sequence=4))
        obs=bridge.robotwin_obs_to_xpolicylab(observation_fixture(True),task_env=task)
        self.assertEqual(obs['additional_info'].get('policy_contact'),task.get_policy_contact_info())

    def test_terminal_feedback_is_delivered_only_for_versioned_packet(self):
        calls=[]
        task=SimpleNamespace(safety_abort=True,eval_success=False,take_action_cnt=1,step_lim=10,
            get_obs=lambda:observation_fixture(True),get_instruction=lambda:'stack',
            robot_mode='tri_arm',last_action_result={'reason':'CONTACT_LIMIT'},
            get_policy_contact_info=lambda:dict(protocol='policy_contact_v2'))
        client=SimpleNamespace(call=lambda **kw:calls.append(kw))
        fn=getattr(bridge,'send_terminal_policy_feedback',None)
        self.assertIsNotNone(fn)
        fn(task,client,{'protocol':'policy_contact_v2'},env_idx=2,frequency=30)
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0]['func_name'],'update_obs')
        self.assertEqual(calls[0]['obs']['additional_info']['action_feedback']['reason'],'CONTACT_LIMIT')
        fn(task,client,[0.]*21,env_idx=2,frequency=30)
        self.assertEqual(len(calls),1)

    def test_terminal_transport_failure_does_not_rewrite_physical_success(self):
        task=SimpleNamespace(safety_abort=False,eval_success=True,take_action_cnt=1,step_lim=10,
            get_obs=lambda:observation_fixture(True),get_instruction=lambda:'stack',
            robot_mode='tri_arm',last_action_result={'accepted':True},get_policy_contact_info=lambda:None)
        def fail(**kw):raise RuntimeError('client disconnected')
        result=bridge.send_terminal_policy_feedback(task,SimpleNamespace(call=fail),
                {'protocol':'policy_contact_v2'},env_idx=0,frequency=30)
        self.assertFalse(result);self.assertTrue(task.eval_success)
        self.assertIn('client disconnected',task.policy_feedback_error)

    def test_legacy_flat_path_preserved(self):
        calls=[];task=SimpleNamespace(robot_mode='tri_arm',take_action=lambda action,action_type:calls.append((action,action_type)) or True)
        self.dispatch(task,[0.,0.,0.,0.,0.,0.,.5]*3,action_type='joint',current_observation=observation_fixture(True))
        self.assertEqual(calls[0][1],'qpos');self.assertEqual(calls[0][0].shape,(21,))

if __name__=='__main__':unittest.main()
