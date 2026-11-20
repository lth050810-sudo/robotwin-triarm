import unittest
from unittest.mock import Mock
from envs.task_support.stack_blocks_triarm.factory_task import FactoryProbe


class PandaWaitingTests(unittest.TestCase):
    def test_waiting_path_moves_toward_third_base_through_guarded_executor(self):
        task=object.__new__(FactoryProbe);task.factory_native_lift=False
        task.move_by_displacement=Mock(return_value='guarded action')
        task.move=Mock(side_effect=lambda action:task.factory_native_lift)
        self.assertTrue(task.park_waiting_green())
        args=task.move_by_displacement.call_args
        self.assertEqual(args.args[0].canonical,'arm_2')
        self.assertEqual(args.kwargs,{'y':.20})
        task.move.assert_called_once_with('guarded action')
        self.assertFalse(task.factory_native_lift)

    def test_rejection_and_exception_cannot_leave_transport_scope_active(self):
        task=object.__new__(FactoryProbe);task.move_by_displacement=lambda *a,**k:None
        task.move=lambda action:False
        self.assertFalse(task.park_waiting_green());self.assertFalse(task.factory_native_lift)
        task.move=Mock(side_effect=ValueError('collision'))
        with self.assertRaises(ValueError):task.park_waiting_green()
        self.assertFalse(task.factory_native_lift)

if __name__=='__main__':unittest.main()
