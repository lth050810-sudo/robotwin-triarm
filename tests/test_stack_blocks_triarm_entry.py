import importlib
import unittest
from unittest.mock import patch
from scripts.robot_config import load_task_config
from scripts.task_entry import get_task_class

class EntryTests(unittest.TestCase):
    def test_task_uses_same_class_in_direct_and_expert_routes(self):
        try:
            direct = importlib.import_module('envs.stack_blocks_triarm').stack_blocks_triarm
            routed = get_task_class('stack_blocks_triarm')
        except ModuleNotFoundError as exc:
            self.fail('Formal task unavailable: '+str(exc))
        self.assertIs(routed, direct)
        self.assertEqual(direct.__module__, 'envs.stack_blocks_triarm')

    def test_test_config_resolves_without_enabling_collection(self):
        try: args, name = load_task_config('stack_blocks_triarm', 'stack_blocks_triarm_test')
        except FileNotFoundError as exc: self.fail('Dedicated test config missing: '+str(exc))
        self.assertEqual(args['robot_mode'], 'tri_arm')
        self.assertEqual(args['arm_order'], ['arm_0','arm_1','arm_2'])
        self.assertFalse(args['collect_data'])
        self.assertFalse(args['save_data'])
        self.assertFalse(args['domain_randomization']['random_table_height'])

    def test_wrong_mode_and_unvalidated_collection_reject_before_scene(self):
        try: cls = get_task_class('stack_blocks_triarm')
        except ModuleNotFoundError as exc: self.fail(str(exc))
        for kw in ({'robot_mode':'dual_arm'}, {'robot_mode':'tri_arm','save_data':True},
                   {'robot_mode':'tri_arm','collect_data':True}, {'robot_mode':'tri_arm','need_plan':False}):
            with self.subTest(kw=kw), self.assertRaises(ValueError): cls().setup_demo(**kw)

    def test_existing_routes_remain_unchanged(self):
        for task, module in [('stack_blocks_three','envs.stack_blocks_three'),
                             ('sort_woodenblocks_triarm','envs_gen.gpt_sort_woodenblocks_triarm')]:
            self.assertEqual(get_task_class(task).__module__, module)

    def test_new_episode_drops_old_artifact_callback_and_lift_result(self):
        cls=get_task_class('stack_blocks_triarm')
        from envs.task_support.stack_blocks_triarm.factory_task import FactoryProbe
        task=cls();task.stage_observer=lambda row:None;task.actual_lifts_m=[.1]*3
        task.task_stages=[{'label':'old'}];task.expert_completed=True
        # The native scene is expensive; exercise the real wrapper's reset
        # while replacing only scene construction at the inheritance boundary.
        with patch.object(FactoryProbe,'setup_demo',return_value=None):
            task.setup_demo(robot_mode='tri_arm',need_plan=True)
        self.assertNotIn('stage_observer',task.__dict__)
        self.assertNotIn('actual_lifts_m',task.__dict__)
        self.assertEqual(task.task_stages,[])
        self.assertFalse(task.expert_completed)

if __name__ == '__main__': unittest.main()
