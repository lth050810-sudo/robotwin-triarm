import unittest
from unittest.mock import patch, Mock
from scripts.task_entry import get_task_class


class PolicyEntryTests(unittest.TestCase):
    def test_explicit_eval_configuration_can_initialize_policy_controller(self):
        cls=get_task_class('stack_blocks_triarm')
        from envs.task_support.stack_blocks_triarm.factory_task import FactoryProbe
        with patch.object(FactoryProbe,'setup_demo',return_value=None), patch(
                'envs.task_support.stack_blocks_triarm.policy_contact.PolicyContactController',return_value=Mock()) as ctor:
            task=cls();task._contact_profile={}
            try:task.setup_demo(robot_mode='tri_arm',need_plan=True,eval_mode=True,policy_contact_v2=True)
            except ValueError as error:self.fail('Explicit policy mode rejected: '+str(error))
            self.assertEqual(ctor.call_count,1)

    def test_policy_scope_starts_after_native_initialization_and_invalidates_old_session(self):
        cls=get_task_class('stack_blocks_triarm')
        from envs.task_support.stack_blocks_triarm.factory_task import FactoryProbe
        task=cls();old=Mock();task._triarm_contact=old;task._policy_contact_enabled=True
        task._contact_profile={}
        def initialize(instance,**kw):
            self.assertFalse(instance._policy_contact_enabled)
            old.invalidate.assert_called_once_with()
        with patch.object(FactoryProbe,'setup_demo',initialize),patch(
                'envs.task_support.stack_blocks_triarm.policy_contact.PolicyContactController',return_value=Mock()):
            task.setup_demo(robot_mode='tri_arm',need_plan=True,eval_mode=True,policy_contact_v2=True)
        self.assertTrue(task._policy_contact_enabled)

    def test_policy_and_expert_keep_native_panda_planners(self):
        cls=get_task_class('stack_blocks_triarm')
        from envs.task_support.stack_blocks_triarm.factory_task import FactoryProbe
        for enabled in (True,False):
            task=cls();task._contact_profile={};task.robot=Mock()
            planner=Mock(return_value={'status':'Fail'})
            task.robot.third_plan_path=planner
            with patch.object(FactoryProbe,'setup_demo',return_value=None),patch(
                    'envs.task_support.stack_blocks_triarm.policy_contact.PolicyContactController',return_value=Mock()):
                task.setup_demo(robot_mode='tri_arm',need_plan=True,eval_mode=enabled,policy_contact_v2=enabled)
            self.assertIs(task.robot.third_plan_path,planner)

    def test_flag_does_not_open_collection_or_cache_replay(self):
        cls=get_task_class('stack_blocks_triarm')
        for change in ({'collect_data':True},{'save_data':True},{'need_plan':False},{'eval_mode':False}):
            kw=dict(robot_mode='tri_arm',need_plan=True,eval_mode=True,policy_contact_v2=True);kw.update(change)
            with self.subTest(change=change),self.assertRaises(ValueError):cls().setup_demo(**kw)

    def test_explicit_packet_routes_only_to_enabled_controller(self):
        cls=get_task_class('stack_blocks_triarm');task=cls()
        task._policy_contact_enabled=True;task._triarm_contact=Mock()
        task._triarm_contact.apply_packet.return_value=True
        packet={'protocol':'policy_contact_v2'}
        try:self.assertTrue(task.take_action(packet))
        except Exception as error:self.fail('Packet did not reach scoped controller: '+str(error))
        task._triarm_contact.apply_packet.assert_called_once_with(packet)

    def test_policy_config_explicitly_enables_only_evaluation(self):
        from scripts.eval_policy_xpolicylab import load_task_args
        cfg,_=load_task_args(dict(task_name='stack_blocks_triarm',task_config='stack_blocks_triarm_policy',policy_name='fixture'))
        self.assertTrue(cfg['policy_contact_v2'])
        self.assertFalse(cfg['save_data']);self.assertFalse(cfg['collect_data'])
        self.assertEqual(cfg['robot_mode'],'tri_arm')
        self.assertEqual(cfg['arm_joint_dims'],[7,7,7])
        self.assertEqual(cfg['joint_action_dim'],24)

    def test_unenabled_task_rejects_versioned_packet(self):
        task=get_task_class('stack_blocks_triarm')()
        with self.assertRaises(ValueError):task.take_action({'protocol':'policy_contact_v2'})

if __name__=='__main__':unittest.main()
