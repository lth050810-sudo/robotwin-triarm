"""Separate commanded gripper targets from real feedback and preserve idle holding."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs.robot.triarm_robot import TriArmRobot
from test_triarm_control_contract import FakeJoint, FakeEntity


def make_robot():
    robot = object.__new__(TriArmRobot)
    for side in ("left", "right", "third"):
        joints = [FakeJoint(f"{side}{index}") for index in range(6)]
        gripper = FakeJoint(f"{side}_grip", .04)
        setattr(robot, side + "_arm_joints", joints)
        setattr(robot, side + "_gripper", [(gripper, 1.0, 0.0)])
        setattr(robot, side + "_entity", FakeEntity(joints + [gripper], [0.0] * 6 + [.015]))
        setattr(robot, side + "_homestate", [0.0] * 6)
        setattr(robot, side + "_gripper_scale", [-.01, .04])
        setattr(robot, side + "_gripper_val", 0.0)
    return robot


class TriarmFeedbackTest(unittest.TestCase):
    def test_home_sets_open_command_and_zero_velocities(self):
        robot = make_robot()
        robot.move_to_homestate()
        self.assertEqual(robot.get_third_gripper_val(), 1.0)
        self.assertAlmostEqual(robot.third_gripper[0][0].get_drive_target()[0], .04)
        self.assertTrue(all(j.velocity_target == 0 for j in robot.third_arm_joints))

    def test_real_joint_state_uses_measured_gripper_not_command_cache(self):
        robot = make_robot()
        robot.third_gripper_val = 1.0
        self.assertAlmostEqual(robot.get_third_arm_real_jointState()[-1], .5)
        self.assertAlmostEqual(robot.get_third_gripper_val(), 1.0)

    def test_half_open_feedback_cannot_be_reported_fully_open_or_closed(self):
        robot = make_robot()
        robot.third_gripper_val = 1.0
        self.assertFalse(robot.is_third_gripper_open())
        robot.third_gripper_val = 0.0
        self.assertFalse(robot.is_third_gripper_close())

    def test_all_three_real_states_and_predicates_use_feedback(self):
        robot = make_robot()
        for side in ("left", "right", "third"):
            setattr(robot, side + "_gripper_val", 1.)
            self.assertAlmostEqual(getattr(robot, "get_" + side + "_arm_real_jointState")()[-1], .5)
            self.assertFalse(getattr(robot, "is_" + side + "_gripper_open")())
            self.assertTrue(getattr(robot, "is_" + side + "_gripper_open_half")())

    def test_nonfinite_gripper_command_is_rejected_without_changing_cache(self):
        robot = make_robot()
        for side, tag in (("left", "left"), ("right", "right"), ("third", "arm_2")):
            with self.assertRaises(ValueError):
                robot.set_gripper(float('nan'), tag)
            self.assertEqual(getattr(robot, side + "_gripper_val"), 0.)

    def test_panda_third_physically_closed_limit_is_not_a_float_boundary_failure(self):
        robot = make_robot()
        robot.third_gripper_scale = [0., .04]
        robot.third_entity.qpos[-1] = 1e-8
        self.assertTrue(robot.is_third_gripper_close())

    def test_applied_gripper_target_is_distinct_from_requested_target(self):
        robot = make_robot()
        robot.set_gripper(0.0, "arm_2", gripper_eps=-.1)
        self.assertEqual(robot.get_third_gripper_val(), 0.0)
        self.assertAlmostEqual(robot.third_gripper[0][0].get_drive_target()[0], .035)
        self.assertAlmostEqual(robot.get_third_arm_real_jointState()[-1], .5)
        self.assertAlmostEqual(robot.get_gripper_target("arm_2"), .9)

    def test_stop_motion_clears_all_velocities_without_changing_position_targets(self):
        robot = make_robot()
        robot.third_arm_joints[0].set_drive_target(.3)
        robot.stop_motion()
        self.assertEqual(robot.third_arm_joints[0].get_drive_target()[0], .3)
        for side in ("left", "right", "third"):
            self.assertTrue(all(j.velocity_target == 0 for j in getattr(robot, side + "_arm_joints")))

    def test_invalid_velocity_length_cannot_partially_set_third_arm(self):
        robot = make_robot()
        with self.assertRaises(ValueError):
            robot.set_arm_joints(np.ones(6), np.zeros(5), "arm_2")
        self.assertTrue(all(j.get_drive_target()[0] == 0 for j in robot.third_arm_joints))

    def test_passive_forces_refresh_each_unique_articulation(self):
        robot = make_robot()
        robot.right_entity = robot.left_entity
        robot.apply_passive_forces()
        self.assertIsNotNone(robot.left_entity.qf)
        self.assertIsNotNone(robot.third_entity.qf)


if __name__ == "__main__":
    unittest.main()
