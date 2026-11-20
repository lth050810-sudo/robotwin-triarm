import unittest
from unittest.mock import patch
from run_tri_panda_timing import install_instrumentation


class TimingTests(unittest.TestCase):
    def test_candidate_bound_preflight_alias_is_timed_and_restored(self):
        import envs.robot.triarm_execution as e
        from envs.task_support.stack_blocks_triarm import cube_candidate
        old=cube_candidate.check_controls;stats={}
        with patch.object(e,'check_controls',return_value='candidate'):
            restore=install_instrumentation(stats,[])
            try:
                self.assertIs(cube_candidate.check_controls,e.check_controls)
                self.assertEqual(cube_candidate.check_controls(object(),{}),'candidate')
                self.assertEqual(stats['preflight']['calls'],1)
            finally:restore()
        self.assertIs(cube_candidate.check_controls,old)

    def test_task_override_is_timed_and_restored(self):
        from envs.task_support.stack_blocks_triarm.factory_contact import FactoryController
        from envs.task_support.stack_blocks_triarm.factory_sync import FactoryBatchController
        answer={'collisions':[]};stats={};slow=[]
        with patch.object(FactoryController,'classify_current',return_value=answer) as original:
            restore=install_instrumentation(stats,slow)
            try:
                self.assertIs(FactoryBatchController.classify_current(object(),{}),answer)
                self.assertEqual(stats['contact_classification']['calls'],1)
            finally:restore()
            self.assertIs(FactoryBatchController.classify_current,original)

    def test_guard_bound_default_uses_same_timed_query(self):
        import envs.robot.triarm_execution as e
        stats={};slow=[];old=e.ExecutionGuard.__init__.__kwdefaults__.copy()
        with patch.object(e,'check_current',return_value={'accepted':True}) as original:
            restore=install_instrumentation(stats,slow)
            try:
                self.assertIs(e.ExecutionGuard.__init__.__kwdefaults__['current_query'],e.check_current)
                self.assertTrue(e.ExecutionGuard.__init__.__kwdefaults__['current_query'](object())['accepted'])
                self.assertEqual(stats['current']['calls'],1)
            finally:restore()
            self.assertIs(e.check_current,original)
        self.assertEqual(e.ExecutionGuard.__init__.__kwdefaults__,old)

    def test_rejection_and_exception_are_not_hidden_by_timing(self):
        import envs.robot.triarm_execution as e
        stats={};slow=[]
        with patch.object(e,'check_controls',side_effect=TimeoutError('original budget')):
            restore=install_instrumentation(stats,slow)
            try:
                with self.assertRaisesRegex(TimeoutError,'original budget'):e.check_controls(object(),{})
                self.assertEqual(stats['preflight']['calls'],1)
            finally:restore()


if __name__=='__main__':unittest.main()
