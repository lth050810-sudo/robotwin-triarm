"""Every independent body must start at its own configured pose before stepping."""
import unittest
import numpy as np
import test_triarm_initial_pose as initial
from test_triarm_initial_pose import Body


class PandaInitialization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        initial.RuntimeInitialPose.setUpClass()
        cls.robot_class = initial.RuntimeInitialPose.module.TriArmRobot

    def test_all_sides_apply_only_their_own_state_and_drive_targets(self):
        robot = object.__new__(self.robot_class)
        for side in ('left', 'right', 'third'):
            setattr(robot, side+'_entity', Body())
            setattr(robot, side+'_arm_joints_name', ['a', 'b'])
            setattr(robot, side+'_homestate', [.1, -.1])
            setattr(robot, '_'+side+'_initial_pose_applied', False)
            setattr(robot, side+'_gripper_scale', [0., .04])
            setattr(robot, side+'_gripper_name', {'base': 'finger', 'mimic': []})
            setattr(robot, '_'+side+'_initial_gripper_applied', False)
        for side in ('left', 'right', 'third'):
            robot._initialize_arm_pose(side, [.1, -.1])
            robot._initialize_gripper_open(side)
            body = getattr(robot, side+'_entity')
            np.testing.assert_allclose(body.q, [.04, -.1, .1], atol=1e-9)
            np.testing.assert_allclose([j.target for j in body.joints], body.q)
            self.assertEqual(getattr(robot, side+'_gripper_val'), 1.)
            with self.assertRaises(RuntimeError): robot._initialize_arm_pose(side, [.1, -.1])
        self.assertEqual([getattr(robot, s+'_entity').writes for s in ('left','right','third')], [2,2,2])

    def test_invalid_second_side_leaves_first_side_and_itself_unchanged(self):
        robot = object.__new__(self.robot_class)
        robot.left_entity = Body(); before = robot.left_entity.q.copy()
        robot.right_entity = Body(); robot.right_arm_joints_name = ['a', 'b']
        robot.right_homestate = [.1, 2.]; robot._right_initial_pose_applied = False
        with self.assertRaises(ValueError): robot._initialize_arm_pose('right', [.1, 2.])
        self.assertEqual(robot.right_entity.writes, 0)
        np.testing.assert_array_equal(robot.left_entity.q, before)


if __name__ == '__main__': unittest.main()
