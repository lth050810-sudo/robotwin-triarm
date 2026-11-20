"""Policy-action routing and failure contracts; planning/physics are explicit doubles."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs._base_task import Base_Task
from execution_guard_fixture import PermitExecution


class Joint:
    def get_limits(self):
        return np.asarray([[-2.0, 2.0]])


class Planner:
    def __init__(self, samples):
        self.samples = samples
        self.paths = []
        self.fail = False

    def TOPP(self, path, dt, verbose=True):
        self.paths.append(np.array(path))
        if self.fail:
            raise RuntimeError("intentional trajectory failure")
        positions = np.linspace(path[0], path[-1], self.samples)
        velocities = np.ones_like(positions) * 0.1
        return None, positions, velocities, None, self.samples * dt


class ControlRobot:
    def __init__(self):
        self.commands = []
        self.grippers = []
        self.ee_calls = []
        self.holds = 0
        self.compensations = 0
        self.third_ee_fail = False
        for side, length in (("left", 2), ("right", 3), ("third", 5)):
            setattr(self, side + "_arm_joints", [Joint() for _ in range(6)])
            setattr(self, side + "_mplib_planner", Planner(length))

    def get_left_arm_real_jointState(self):
        return [0.0] * 6 + [1.0]

    get_right_arm_real_jointState = get_left_arm_real_jointState
    get_third_arm_real_jointState = get_left_arm_real_jointState

    def get_left_arm_jointState(self):
        return [0.5] * 6 + [1.0]

    get_right_arm_jointState = get_left_arm_jointState
    get_third_arm_jointState = get_left_arm_jointState

    def get_left_gripper_val(self):
        return 1.0

    get_right_gripper_val = get_left_gripper_val
    get_third_gripper_val = get_left_gripper_val

    def get_gripper_target(self, arm_tag):
        return 1.0

    def set_arm_joints(self, position, velocity, arm_tag):
        self.commands.append((arm_tag, np.array(position), np.array(velocity)))

    def set_gripper(self, value, arm_tag, gripper_eps=0.1):
        self.grippers.append((arm_tag, float(value)))

    def apply_passive_forces(self):
        self.compensations += 1

    def stop_motion(self):
        self.holds += 1

    def _ee_plan(self, pose, arm):
        self.ee_calls.append((arm, np.array(pose)))
        if arm == "arm_2" and self.third_ee_fail:
            return {"status": "Fail"}
        return {"status": "Success", "position": np.zeros((3, 6)), "velocity": np.zeros((3, 6))}

    def left_plan_path(self, pose):
        return self._ee_plan(pose, "left")

    def right_plan_path(self, pose):
        return self._ee_plan(pose, "right")

    def third_plan_path(self, pose):
        return self._ee_plan(pose, "arm_2")


class Scene:
    def __init__(self, robot):
        self.robot = robot
        self.samples = []

    def get_timestep(self):
        return 1 / 250

    def step(self):
        self.samples.append(len(self.robot.commands))


def make_task(mode="tri_arm"):
    task = object.__new__(Base_Task)
    task.robot_mode = mode
    task._execution_guard = PermitExecution(task)
    task.robot = ControlRobot()
    task.scene = Scene(task.robot)
    task.take_action_cnt = 0
    task.step_lim = 20
    task.eval_success = False
    task.eval_video_path = None
    task.render_freq = 0
    task._update_render = lambda: None
    task.check_success = lambda: False
    task.get_obs = lambda: {}
    return task


def qpos_action():
    return np.array([0.1] * 6 + [0.2] + [0.2] * 6 + [0.4] + [0.3] * 6 + [0.6])


class TriarmPolicyControlTest(unittest.TestCase):
    def test_all_three_arms_and_grippers_receive_their_own_targets(self):
        task = make_task()
        task.take_action(qpos_action())
        for arm, target, gripper in (("left", .1, .2), ("right", .2, .4), ("arm_2", .3, .6)):
            commands = [entry for entry in task.robot.commands if entry[0] == arm]
            self.assertTrue(commands, arm)
            np.testing.assert_allclose(commands[-1][1], [target] * 6)
            np.testing.assert_allclose(commands[-1][2], np.zeros(6))
            self.assertAlmostEqual([v for tag, v in task.robot.grippers if tag == arm][-1], gripper)
        self.assertTrue(task.last_action_result["success"])

    def test_plans_start_from_feedback_not_old_drive_targets(self):
        task = make_task()
        task.take_action(qpos_action())
        for side in ("left", "right", "third"):
            planner = getattr(task.robot, side + "_mplib_planner")
            self.assertEqual(len(planner.paths), 1)
            np.testing.assert_allclose(planner.paths[0][0], np.zeros(6))

    def test_different_length_plans_are_synchronized_and_compensated_every_step(self):
        task = make_task()
        task.take_action(qpos_action())
        self.assertEqual(task.scene.samples, list(range(3, 3 * len(task.scene.samples) + 1, 3)))
        self.assertEqual(task.robot.compensations, len(task.scene.samples))
        self.assertGreater(task.robot.holds, 0)

    def test_stationary_arms_still_allow_gripper_only_commands(self):
        task = make_task()
        action = np.zeros(21)
        action[[6, 13, 20]] = [.2, .4, .6]
        task.take_action(action)
        self.assertTrue(task.last_action_result["success"])
        self.assertEqual([v for tag, v in task.robot.grippers if tag == "arm_2"][-1], .6)

    def test_sub_tolerance_tracking_error_does_not_require_degenerate_topp(self):
        task = make_task()
        task.robot.get_right_arm_real_jointState = lambda: [1e-5] * 6 + [1.]
        task.robot.right_mplib_planner.fail = True
        action = qpos_action()
        action[7:13] = 0.
        self.assertTrue(task.take_action(action))
        self.assertEqual(task.robot.right_mplib_planner.paths, [])

    def test_failed_third_plan_does_not_partially_move_other_arms_or_grippers(self):
        task = make_task()
        task.robot.third_mplib_planner.fail = True
        task.take_action(qpos_action())
        self.assertEqual(task.robot.commands, [])
        self.assertEqual(task.robot.grippers, [])
        self.assertEqual(task.scene.samples, [])
        self.assertFalse(task.last_action_result["success"])
        self.assertEqual(task.last_action_result["arm"], "arm_2")

    def test_ee_actions_route_all_three_seven_value_poses(self):
        task = make_task()
        pose = [.1, .2, .3, 1, 0, 0, 0]
        task.take_action(np.array(pose + [.2] + pose + [.4] + pose + [.6]), "ee")
        self.assertEqual([arm for arm, _ in task.robot.ee_calls], ["left", "right", "arm_2"])
        self.assertTrue(task.last_action_result["success"])

    def test_failed_ee_plan_leaves_all_drives_untouched(self):
        task = make_task()
        task.robot.third_ee_fail = True
        task.take_action(np.array([.1, .2, .3, 1, 0, 0, 0, .5] * 3), "ee")
        self.assertEqual(task.robot.commands, [])
        self.assertEqual(task.robot.grippers, [])
        self.assertFalse(task.last_action_result["success"])

    def test_malformed_actions_fail_before_counting_or_commanding(self):
        for action, kind in ((np.zeros(14), "qpos"), (np.zeros(22), "qpos"),
                             (np.full(21, np.nan), "qpos"), (np.zeros((1, 21)), "qpos"),
                             (qpos_action(), "unknown"), (np.zeros(24), "ee"),
                             (np.full(21, 3.0), "qpos")):
            with self.subTest(shape=action.shape, kind=kind):
                task = make_task()
                with self.assertRaises(ValueError):
                    task.take_action(action, kind)
                self.assertEqual(task.take_action_cnt, 0)
                self.assertEqual(task.robot.commands, [])

    def test_exceeded_step_limit_cannot_execute_another_action(self):
        task = make_task()
        task.take_action_cnt = task.step_lim + 1
        task.take_action(qpos_action())
        self.assertEqual(task.robot.commands, [])

    def test_non_eval_environment_without_step_limit_can_execute(self):
        task = make_task()
        task.step_lim = None
        self.assertTrue(task.take_action(qpos_action()))

    def test_repeated_close_does_not_release_a_blocked_grasp(self):
        task = make_task()
        task.robot.get_gripper_target = lambda tag: 0.
        action = qpos_action()
        action[[6, 13, 20]] = 0.
        task.take_action(action)
        self.assertTrue(all(value == 0. for _, value in task.robot.grippers))

    def test_early_task_success_still_clears_velocity_targets(self):
        task = make_task()
        task.check_success = lambda: True
        self.assertTrue(task.take_action(qpos_action()))
        self.assertTrue(task.eval_success)
        self.assertEqual(len(task.scene.samples), 1)
        self.assertEqual(task.robot.holds, 1)

    def test_physics_error_still_clears_velocity_targets(self):
        task = make_task()
        def fail():
            raise RuntimeError("physics error")
        task.scene.step = fail
        with self.assertRaisesRegex(RuntimeError, "physics error"):
            task.take_action(qpos_action())
        self.assertEqual(task.robot.holds, 1)
        self.assertFalse(task.last_action_result['success'])

    def test_legacy_dual_arm_targets_are_still_routed(self):
        task = make_task("dual_arm")
        task.take_action(qpos_action()[:14])
        self.assertEqual(set(tag for tag, _, _ in task.robot.commands), {"left", "right"})
        self.assertEqual(task.robot.compensations, 0)


if __name__ == "__main__":
    unittest.main()
