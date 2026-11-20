"""Real recording methods over explicit, non-GPU articulation/camera doubles."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from test_triarm_recording_contract import make_observation_task
from test_triarm_feedback import make_robot
from execution_guard_fixture import PermitExecution


class ClockScene:
    def __init__(self, robot):
        self.robot = robot
        self.dt = .004
        self.steps = 0
        self.fail = False

    def get_timestep(self):
        return self.dt

    def step(self):
        if self.fail:
            raise RuntimeError('step failed')
        self.steps += 1
        self.robot.left_entity.qpos[0] = self.steps


class Cameras:
    def __init__(self, scene):
        self.scene = scene
        self.frame = 0

    def update_picture(self):
        self.frame = self.scene.steps

    def get_config(self):
        return {'head_camera': {}}

    def get_rgb(self):
        return {'head_camera': {'rgb': np.full((4, 4, 3), self.frame, dtype=np.uint8)}}


def task_fixture(mode='tri_arm'):
    task = make_observation_task(mode)
    task._execution_guard = PermitExecution(task)
    task.robot = make_robot()
    task.scene = ClockScene(task.robot)
    task.cameras = Cameras(task.scene)
    task.data_type['rgb'] = True
    task._sim_step = 0
    task._sim_time = 0.
    task.get_arm_pose = lambda arm: [1., 2., 3., 1., 0., 0., 0.]
    for side in ('left', 'right', 'third'):
        getattr(task.robot, side + '_arm_joints')[0].set_drive_target(.8)
    return task


class RecordingSemanticsTest(unittest.TestCase):
    def test_observation_distinguishes_measured_applied_and_requested_values(self):
        task = task_fixture()
        obs = task.get_obs()
        self.assertIn('joint_state', obs)
        self.assertIn('control_target', obs)
        np.testing.assert_allclose(obs['joint_state']['vector'][[0, 7, 14]], [0., 0., 0.])
        np.testing.assert_allclose(obs['control_target']['vector'][[0, 7, 14]], [.8, .8, .8])
        np.testing.assert_allclose(obs['joint_state']['vector'][[6, 13, 20]], [.5, .5, .5])
        np.testing.assert_allclose(obs['control_target']['vector'][[6, 13, 20]], [1., 1., 1.])
        # Legacy cache retains requested command, not redefined as applied/real.
        np.testing.assert_allclose(obs['joint_action']['vector'][[6, 13, 20]], [0., 0., 0.])
        self.assertAlmostEqual(obs['ee_state']['arm_2_gripper'], .5)
        self.assertEqual(obs['endpose']['arm_2_gripper'], 0.)

    def test_dual_observation_preserves_old_layout_and_adds_real_fourteen_values(self):
        task = task_fixture('dual_arm')
        obs = task.get_obs()
        self.assertIn('joint_state', obs)
        self.assertEqual(obs['joint_action']['vector'].shape, (14,))
        self.assertEqual(obs['joint_state']['vector'].shape, (14,))
        self.assertNotIn('arm_2', obs['joint_state'])
        self.assertEqual(set(obs['joint_action']), {'left_arm', 'right_arm', 'left_gripper', 'right_gripper', 'vector'})

    def test_images_and_state_share_physics_step_and_get_obs_does_not_step(self):
        task = task_fixture()
        task._step_scene()
        obs = task.get_obs()
        self.assertIn('recording', obs)
        self.assertEqual(obs['recording']['sim_step'], 1)
        self.assertAlmostEqual(obs['recording']['sim_time'], .004)
        self.assertEqual(obs['joint_state']['left_arm'][0], 1.)
        self.assertTrue(np.all(obs['observation']['head_camera']['rgb'] == 1))
        again = task.get_obs()
        self.assertEqual(again['recording'], obs['recording'])
        self.assertEqual(task.scene.steps, 1)

    def test_clock_accumulates_actual_changed_timesteps_and_ignores_failed_steps(self):
        task = task_fixture('dual_arm')
        task._step_scene()
        task.scene.dt = .01
        task._step_scene()
        self.assertEqual(task._sim_step, 2)
        self.assertAlmostEqual(task._sim_time, .014)
        task.scene.fail = True
        with self.assertRaises(RuntimeError):
            task._step_scene()
        self.assertEqual(task._sim_step, 2)
        self.assertAlmostEqual(task._sim_time, .014)

    def test_repeated_save_at_same_step_is_not_a_zero_duration_training_pair(self):
        task = task_fixture()
        with tempfile.TemporaryDirectory() as directory:
            task.save_dir = directory
            task.save_data = True
            task.ep_num = 0
            task.FRAME_IDX = 0
            task._take_picture()
            task._take_picture()
            self.assertEqual(task.FRAME_IDX, 1)
            task._step_scene()
            task._take_picture()
            self.assertEqual(task.FRAME_IDX, 2)
            self.assertEqual(len(list(Path(directory).rglob('*.pkl'))), 2)

    def test_snapshot_values_do_not_change_when_hardware_changes(self):
        task = task_fixture()
        obs = task.get_obs()
        self.assertIn('joint_state', obs)
        task.robot.third_entity.qpos[0] = 99
        self.assertEqual(obs['joint_state']['arm_2'][0], 0.)


if __name__ == '__main__':
    unittest.main()
