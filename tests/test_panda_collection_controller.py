"""Collection hooks must preserve real pre-physics ordering and fresh feedback."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
from envs.robot.triarm_contact import ContactController
from envs.task_support.stack_blocks_triarm.factory_sync import FactoryBatchController
from envs.task_support.stack_blocks_triarm.three_layer import ThreeLayerController


class ControllerCollectionTests(unittest.TestCase):
    def setUp(self):
        self.c=object.__new__(FactoryBatchController)
        self.j=NS(feedback_scope=False,before_step=Mock(),record_adaptive=Mock())
        self.plan=dict(status='Success',position=[[0.]*7,[.1]*7],velocity=[[0.]*7]*2)
        self.c.task=NS(_collection_journal=self.j,need_plan=False,_sim_step=10,factory_phase='place_0',
                       left_move_to_pose=Mock(return_value=self.plan),left_joint_path=[])
        self.c.middle=None;self.c.events=[]
        self.entry=dict(side='left',arm='arm_0',index=0)

    def test_applied_snapshot_runs_after_the_original_contact_frame_capture(self):
        seen=[]
        self.j.before_step.side_effect=lambda:seen.append(self.c.task.last_command)
        def original(controller):controller.task.last_command='final_before_physics'
        with patch.object(ContactController,'capture_contact_frames',original):self.c.capture_contact_frames()
        self.assertEqual(seen,['final_before_physics'])

    def test_local_setdown_replans_without_consuming_nominal_cache(self):
        target=[0,0,1,1,0,0,0]
        with patch('envs.robot.triarm_contact_motion.plan_setdown',return_value=self.plan) as planner:
            self.assertEqual(self.c._plan_setdown(self.entry,target),self.plan)
        self.c.task.left_move_to_pose.assert_not_called()
        self.assertIsNone(planner.call_args.kwargs.get('recorded_plan'))
        self.j.record_adaptive.assert_called_once()
        self.assertEqual(self.c.task.left_joint_path,[])

    def test_centering_scope_is_fresh_and_clears_on_success_or_exception(self):
        for fail in (False,True):
            def original(controller,entry,target):
                self.assertTrue(controller.task._collection_journal.feedback_scope)
                if fail:raise ValueError('Original centering failure')
                return True
            with patch.object(ThreeLayerController,'_move_centering',original):
                if fail:
                    with self.assertRaisesRegex(ValueError,'Original centering failure'):
                        self.c._move_centering(self.entry,[0,0,1,1,0,0,0])
                else:self.assertTrue(self.c._move_centering(self.entry,[0,0,1,1,0,0,0]))
            self.assertFalse(self.j.feedback_scope)

if __name__=='__main__':unittest.main()
