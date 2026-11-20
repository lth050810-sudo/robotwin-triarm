"""Exercise actual inherited replay action builders without creating a scene."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock
from envs.stack_blocks_triarm import stack_blocks_triarm
from envs.utils import ArmTag


class ReplayActionBuilderTests(unittest.TestCase):
    def task(self):
        task=stack_blocks_triarm();task.need_plan=False;task.plan_success=True
        task._collection_journal=NS(cursor=object())
        task._triarm_contact=NS(issue_grasp=Mock(return_value='fresh-grasp'),
            issue_place=Mock(return_value=('fresh-place','fresh-release')),issue_descent=Mock(return_value='fresh-descent'))
        return task

    def test_grasp_replay_consumes_recorded_pose_commands_and_requests_fresh_authority(self):
        task=self.task();actor=object();arm=ArmTag('arm_0')
        pre=[0,0,1.08,1,0,0,0];grasp=[0,0,1,1,0,0,0]
        task.choose_grasp_pose=Mock(return_value=(pre,grasp))
        _,actions=task.grasp_actor(actor,arm,pre_grasp_dis=.08)
        task.choose_grasp_pose.assert_called_once()
        self.assertEqual([a.target_pose for a in actions[:2]],[pre,grasp])
        self.assertEqual(actions[-1].args['_controlled_contact'],'fresh-grasp')
        task._triarm_contact.issue_grasp.assert_called_once_with(actor,'arm_0')
        self.assertFalse(task.need_plan)

    def test_placement_replay_resolves_current_targets_and_preserves_fresh_tokens(self):
        task=self.task();actor=object();arm=ArmTag('arm_2');target=[0,0,1,1,0,0,0]
        pre=[0,0,1.08,1,0,0,0];pose=[0,0,1,1,0,0,0]
        task.get_place_pose=Mock(side_effect=[pre,pose])
        _,actions=task.place_actor(actor,arm,target,pre_dis=.08,dis=0.,pre_dis_axis=[0.,0.,-1.])
        self.assertEqual(task.get_place_pose.call_count,2)
        self.assertEqual([a.target_pose for a in actions[:2]],[pre,pose])
        self.assertEqual([a.args['_controlled_contact'] for a in actions],['fresh-place','fresh-descent','fresh-release'])
        task._triarm_contact.issue_place.assert_called_once_with(actor,'arm_2',target)
        self.assertFalse(task.need_plan)

if __name__=='__main__':unittest.main()
