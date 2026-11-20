import importlib
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_action_module():
    return importlib.import_module("envs.utils.action")


class ArmTagCompatibilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.action = load_action_module()

    def test_legacy_names_and_canonical_names_address_the_same_aloha_arms(self):
        ArmTag = self.action.ArmTag

        self.assertEqual(ArmTag("left"), ArmTag("arm_0"))
        self.assertEqual(ArmTag("right"), ArmTag("arm_1"))
        self.assertEqual("left", str(ArmTag("left")))
        self.assertEqual("right", str(ArmTag("right")))
        self.assertEqual("arm_0", ArmTag("left").canonical)
        self.assertEqual("arm_1", ArmTag("right").canonical)

    def test_third_arm_is_valid_but_has_no_binary_opposite(self):
        ArmTag = self.action.ArmTag
        third = ArmTag("arm_2")

        self.assertEqual("arm_2", str(third))
        self.assertEqual("arm_2", third.canonical)
        with self.assertRaisesRegex(ValueError, "arm_2.*opposite"):
            _ = third.opposite

    def test_actions_accept_all_canonical_arm_names(self):
        Action = self.action.Action

        for arm_name in ("arm_0", "arm_1", "arm_2"):
            action = Action(arm_name, "open")
            self.assertEqual(arm_name, action.arm_tag.canonical)


class FakeJoint:
    def __init__(self, name, value=0.0):
        self.name = name
        self.drive_target = np.array([value], dtype=float)
        self.velocity_target = None

    def get_name(self):
        return self.name

    def get_drive_target(self):
        return self.drive_target

    def set_drive_target(self, value):
        self.drive_target = np.array([value], dtype=float)

    def set_drive_velocity_target(self, value):
        self.velocity_target = float(value)


class FakeEntity:
    def __init__(self, joints, qpos):
        self.joints = joints
        self.qpos = np.asarray(qpos, dtype=float)
        self.qf = None

    def get_active_joints(self):
        return self.joints

    def get_qpos(self):
        return self.qpos

    def compute_passive_force(self, **_kwargs):
        return np.zeros_like(self.qpos)

    def set_qf(self, qf):
        self.qf = np.asarray(qf)


class FakePlanner:
    def __init__(self):
        self.path_args = None

    def plan_path(self, qpos, pose, **kwargs):
        self.path_args = (np.asarray(qpos), pose, kwargs)
        return {
            "status": "Success",
            "position": np.ones((2, 6), dtype=float),
            "velocity": np.zeros((2, 6), dtype=float),
        }

    def plan_grippers(self, now_val, target_val):
        return {
            "per_step": 0.1,
            "num_step": 2,
            "result": np.asarray([now_val, target_val], dtype=float),
        }


class ThirdArmRobotBehaviorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot_module = importlib.import_module("envs.robot.triarm_robot")
        cls.action = load_action_module()

    def make_robot(self):
        robot = object.__new__(self.robot_module.TriArmRobot)
        robot.third_arm_joints = [FakeJoint(f"joint{i}", i / 10) for i in range(1, 7)]
        robot.third_gripper = [
            (FakeJoint("joint7", 0.04), 1.0, 0.0),
            (FakeJoint("joint8", 0.04), 1.0, 0.0),
        ]
        all_joints = robot.third_arm_joints + [item[0] for item in robot.third_gripper]
        robot.third_entity = FakeEntity(all_joints, np.arange(8, dtype=float) / 10)
        robot.third_gripper_scale = [-0.01, 0.04]
        robot.third_gripper_bias = 0.12
        robot.third_gripper_val = 1.0
        robot.third_inv_delta_matrix = np.eye(3)
        robot.third_planner = FakePlanner()
        return robot

    def test_third_planner_uses_real_articulation_state_and_verified_six_joint_group(self):
        robot = self.make_robot()
        target = [0.1, 0.2, 0.9, 1.0, 0.0, 0.0, 0.0]

        result = robot.third_plan_path(target)

        self.assertEqual("Success", result["status"])
        qpos, _pose, kwargs = robot.third_planner.path_args
        np.testing.assert_allclose(np.arange(8, dtype=float) / 10, qpos)
        self.assertEqual("arm_2", kwargs["arms_tag"])
        self.assertEqual((2, 6), result["position"].shape)

    def test_third_joint_and_gripper_commands_change_only_third_hardware(self):
        robot = self.make_robot()

        robot.set_arm_joints(np.arange(6) + 1.0, np.arange(6) / 10, self.action.ArmTag("arm_2"))
        robot.set_gripper(0.0, self.action.ArmTag("arm_2"), gripper_eps=-0.1)

        np.testing.assert_allclose(np.arange(6) + 1.0, [joint.get_drive_target()[0] for joint in robot.third_arm_joints])
        np.testing.assert_allclose(np.arange(6) / 10, [joint.velocity_target for joint in robot.third_arm_joints])
        self.assertLess(robot.get_third_gripper_val(), 0.2)
        self.assertTrue(np.isfinite(robot.get_third_arm_jointState()).all())
        self.assertTrue(np.isfinite(robot.get_third_arm_real_jointState()).all())

    def test_third_gripper_planning_uses_normalized_state(self):
        robot = self.make_robot()

        result = robot.third_plan_grippers(robot.get_third_gripper_val(), 0.0)

        self.assertEqual(2, result["num_step"])
        np.testing.assert_allclose([1.0, 0.0], result["result"])


if __name__ == "__main__":
    unittest.main()
