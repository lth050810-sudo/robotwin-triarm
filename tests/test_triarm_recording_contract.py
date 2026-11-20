import sys
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs._base_task import Base_Task
from envs.utils.action import ArmTag
from test_triarm_control_contract import FakeJoint, FakeEntity


class FakeCameras:
    def update_picture(self):
        return None

    def get_config(self):
        return {}


class RecordingRobot:
    def __init__(self):
        for side, values, grip in (("left", [1., 2.], .1), ("right", [3., 4.], .2), ("third", [5., 6.], .3)):
            joints = [FakeJoint(f"{side}{i}", value) for i, value in enumerate(values)]
            gripper = FakeJoint(side + "_grip", grip)
            setattr(self, side + "_arm_joints", joints)
            setattr(self, side + "_entity", FakeEntity(joints + [gripper], values + [grip]))
            setattr(self, side + "_gripper", [(gripper, 1., 0.)])
            setattr(self, side + "_gripper_scale", [0., 1.])

    def get_left_gripper_val(self):
        return 0.1

    def get_right_gripper_val(self):
        return 0.2

    def get_third_gripper_val(self):
        return 0.3

    def get_left_arm_jointState(self):
        return [1.0, 2.0, 0.1]

    def get_right_arm_jointState(self):
        return [3.0, 4.0, 0.2]

    def get_third_arm_jointState(self):
        return [5.0, 6.0, 0.3]

    def get_left_ee_pose(self):
        return [1.0] * 7

    def get_right_ee_pose(self):
        return [2.0] * 7

    def get_third_ee_pose(self):
        return [3.0] * 7


class FakeScene:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1

    def get_timestep(self):
        return .004


class ControlRobot(RecordingRobot):
    def __init__(self, planning_status="Success"):
        self.planning_status = planning_status
        self.arm_commands = []
        self.gripper_commands = []
        self.compensations = 0
        self.stops = 0
        for side in ("left", "right", "third"):
            setattr(self, side + "_arm_joints", [FakeJoint(f"{side}{i}") for i in range(6)])

    def apply_passive_forces(self):
        self.compensations += 1

    def stop_motion(self):
        self.stops += 1

    def third_plan_path(self, _pose, constraint_pose=None, **_kwargs):
        return {
            "status": self.planning_status,
            "position": np.asarray([[0.1] * 6, [0.2] * 6]),
            "velocity": np.asarray([[0.0] * 6, [0.1] * 6]),
        }

    def third_plan_grippers(self, now_val, target_val):
        return {
            "per_step": -0.1,
            "num_step": 2,
            "result": np.asarray([now_val, target_val]),
        }

    def set_arm_joints(self, position, velocity, arm_tag):
        self.arm_commands.append((str(arm_tag), list(position), list(velocity)))
        # Mirror the real setter's velocity-drive side effect; the checked
        # executor sends zero in the final frame rather than writing it twice.
        side = 'third' if str(arm_tag) == 'arm_2' else str(arm_tag)
        for joint, value in zip(getattr(self, side + '_arm_joints'), velocity):
            joint.set_drive_velocity_target(value)

    def set_gripper(self, value, arm_tag, gripper_eps=0.1):
        self.gripper_commands.append((str(arm_tag), float(value), float(gripper_eps)))


def make_observation_task(robot_mode):
    task = object.__new__(Base_Task)
    task.robot_mode = robot_mode
    task.robot = RecordingRobot()
    task.scene = FakeScene()
    task.cameras = FakeCameras()
    task.data_type = {
        "rgb": False,
        "third_view": False,
        "depth": False,
        "pointcloud": False,
        "endpose": True,
        "qpos": True,
        "mesh_segmentation": False,
        "actor_segmentation": False,
    }
    task.now_obs = {}
    task._update_render = lambda: None
    return task


def make_control_task(status="Success"):
    from execution_guard_fixture import PermitExecution
    task = object.__new__(Base_Task)
    task._execution_guard = PermitExecution(task)
    task.robot_mode = "tri_arm"
    task.robot = ControlRobot(status)
    task.scene = FakeScene()
    task.plan_success = True
    task.need_plan = True
    task.third_joint_path = []
    task.third_cnt = 0
    task.save_freq = None
    task.save_data = False
    task.render_freq = 0
    return task


class TriArmRecordingTest(unittest.TestCase):
    def test_dual_arm_observation_schema_remains_unchanged(self):
        obs = make_observation_task("dual_arm").get_obs()

        self.assertEqual(
            {"left_endpose", "left_gripper", "right_endpose", "right_gripper"},
            set(obs["endpose"]),
        )
        self.assertEqual(
            {"left_arm", "left_gripper", "right_arm", "right_gripper", "vector"},
            set(obs["joint_action"]),
        )
        np.testing.assert_allclose([1.0, 2.0, 0.1, 3.0, 4.0, 0.2], obs["joint_action"]["vector"])

    def test_triarm_observation_adds_arm_2_and_uses_fixed_vector_order(self):
        obs = make_observation_task("tri_arm").get_obs()

        for key in (
            "arm_0_endpose",
            "arm_0_gripper",
            "arm_1_endpose",
            "arm_1_gripper",
            "arm_2_endpose",
            "arm_2_gripper",
        ):
            self.assertIn(key, obs["endpose"])
        for key in (
            "arm_0",
            "arm_0_gripper",
            "arm_1",
            "arm_1_gripper",
            "arm_2",
            "arm_2_gripper",
        ):
            self.assertIn(key, obs["joint_action"])
        np.testing.assert_allclose(
            [1.0, 2.0, 0.1, 3.0, 4.0, 0.2, 5.0, 6.0, 0.3],
            obs["joint_action"]["vector"],
        )

    def test_triarm_trajectory_cache_round_trips_third_joint_path(self):
        task = object.__new__(Base_Task)
        task.robot_mode = "tri_arm"
        task.left_joint_path = [{"position": [[1.0]]}]
        task.right_joint_path = [{"position": [[2.0]]}]
        task.third_joint_path = [{"position": [[3.0]]}]
        with tempfile.TemporaryDirectory() as directory:
            task.save_dir = directory
            task.save_traj_data(0)
            cached = task.load_tran_data(0)

        self.assertEqual(task.third_joint_path, cached["third_joint_path"])
        replay = object.__new__(Base_Task)
        replay.set_path_lst({"need_plan": False, **cached})
        self.assertEqual(task.third_joint_path, replay.third_joint_path)


class ThirdArmRoutingTest(unittest.TestCase):
    def test_move_executes_every_planned_arm_2_joint_sample(self):
        task = make_control_task()

        result = task.move(task.move_to_pose(ArmTag("arm_2"), [0.1, 0.2, 0.9, 1, 0, 0, 0]))

        self.assertIs(result, True)
        self.assertEqual(2, len(task.robot.arm_commands))
        self.assertEqual(["arm_2", "arm_2"], [item[0] for item in task.robot.arm_commands])
        self.assertEqual(2, task.scene.steps)
        self.assertEqual(2, task.robot.compensations)
        self.assertEqual(1, task.robot.stops)
        self.assertTrue(all(j.velocity_target == 0 for j in task.robot.third_arm_joints))
        self.assertEqual(1, len(task.third_joint_path))

    def test_arm_2_planning_failure_sets_plan_success_false(self):
        task = make_control_task("Failure")

        result = task.move(task.move_to_pose(ArmTag("arm_2"), [0.1, 0.2, 0.9, 1, 0, 0, 0]))

        self.assertIs(result, False)
        self.assertIs(task.plan_success, False)
        self.assertEqual([], task.robot.arm_commands)

    def test_move_executes_arm_2_gripper_trajectory(self):
        task = make_control_task()

        result = task.move(task.close_gripper(ArmTag("arm_2")))

        self.assertIs(result, True)
        self.assertEqual(3, len(task.robot.gripper_commands))
        self.assertTrue(all(item[0] == "arm_2" for item in task.robot.gripper_commands))
        self.assertEqual(3, task.scene.steps)


if __name__ == "__main__":
    unittest.main()
