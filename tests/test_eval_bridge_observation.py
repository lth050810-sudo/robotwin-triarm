import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import eval_policy_xpolicylab as bridge


def observation_fixture(tri=True, legacy=False):
    measured, applied, cached, poses = {}, {}, {}, {}
    for index, side in enumerate(('left', 'right', 'arm_2') if tri else ('left', 'right')):
        arm = side + '_arm' if side != 'arm_2' else side
        measured[arm] = np.full(6, .1 * (index + 1))
        applied[arm] = np.full(6, .4 + .1 * index)
        cached[arm] = np.full(6, .7 + .1 * index)
        measured[side + '_gripper'] = .2
        applied[side + '_gripper'] = 0.
        cached[side + '_gripper'] = 1.
        poses[side + '_endpose'] = np.array([.1 * index, .2, .3, 1., 0., 0., 0.])
        poses[side + '_gripper'] = 1.
    obs = dict(joint_action=cached, endpose=poses, observation={
        name: {'rgb': np.full((4, 6, 3), index, dtype=np.uint8)}
        for index, name in enumerate(('head_camera', 'left_camera', 'right_camera', 'third_camera', 'front_camera', 'global_camera'))
        if tri or name not in ('third_camera',)})
    if not legacy:
        ee = copy.deepcopy(poses)
        for key in ee:
            if key.endswith('_gripper'):
                ee[key] = .2
        obs.update(joint_state=measured, control_target=applied, ee_state=ee,
                   recording=dict(schema_version=2, sim_step=10, sim_time=.04, physics_dt=.004))
    return obs


class EvalBridgeObservationTest(unittest.TestCase):
    def test_all_three_arms_export_actual_feedback_not_cached_targets(self):
        state = bridge.convert_state(observation_fixture())
        self.assertIn('arm_2_joint_state', state)
        for key, value in [('left_arm_joint_state', .1), ('right_arm_joint_state', .2), ('arm_2_joint_state', .3)]:
            np.testing.assert_allclose(state[key], [value] * 6)
        for key in ('left_ee_joint_state', 'right_ee_joint_state', 'arm_2_ee_joint_state'):
            np.testing.assert_allclose(state[key], [.2])
        np.testing.assert_allclose(state['arm_2_ee_pose'], [.2, .2, .3, 1., 0., 0., 0.])

    def test_dual_measured_state_preserves_left_right_public_keys(self):
        state = bridge.convert_state(observation_fixture(tri=False))
        self.assertEqual(set(state), {'left_arm_joint_state', 'left_ee_joint_state', 'left_ee_pose',
                                     'right_arm_joint_state', 'right_ee_joint_state', 'right_ee_pose'})
        np.testing.assert_allclose(state['left_arm_joint_state'], [.1] * 6)

    def test_historical_dual_and_tri_keep_numeric_fallback(self):
        for tri in (False, True):
            with self.subTest(tri=tri):
                state = bridge.convert_state(observation_fixture(tri=tri, legacy=True))
                np.testing.assert_allclose(state['left_arm_joint_state'], [.7] * 6)
                np.testing.assert_allclose(state['left_ee_joint_state'], [1.])
                if tri:
                    self.assertIn('arm_2_joint_state', state)
                    np.testing.assert_allclose(state['arm_2_joint_state'], [.9] * 6)

    def test_third_wrist_and_scene_cameras_are_distinct_and_front_wins(self):
        obs = observation_fixture()
        obs['third_view_rgb'] = np.full((4, 6, 3), 99, dtype=np.uint8)
        vision = bridge.convert_vision(obs)
        self.assertEqual(set(vision), {'cam_head', 'cam_left_wrist', 'cam_right_wrist',
                                       'cam_third_wrist', 'cam_third_view', 'cam_global'})
        self.assertTrue(np.all(vision['cam_third_wrist']['color'] == 3))
        self.assertTrue(np.all(vision['cam_third_view']['color'] == 4))
        del obs['observation']['front_camera']
        self.assertTrue(np.all(bridge.convert_vision(obs)['cam_third_view']['color'] == 99))

    def test_metadata_distinguishes_measured_and_historical_state(self):
        obs = observation_fixture()
        converted = bridge.robotwin_obs_to_xpolicylab(obs, instruction='place objects', frequency=30)
        info = converted['additional_info']
        self.assertEqual(info.get('state_source'), 'joint_state')
        self.assertEqual(info.get('recording'), obs['recording'])
        self.assertEqual(converted['instruction'], 'place objects')
        legacy = bridge.robotwin_obs_to_xpolicylab(observation_fixture(legacy=True))
        self.assertEqual(legacy['additional_info']['state_source'], 'joint_action')
        self.assertNotIn('recording', legacy['additional_info'])

    def test_schema_two_missing_feedback_is_not_silently_replaced_by_commands(self):
        for field in ('joint_state', 'ee_state'):
            with self.subTest(field=field):
                obs = observation_fixture()
                obs.pop(field)
                with self.assertRaises(ValueError):
                    bridge.convert_state(obs)
        obs = observation_fixture()
        del obs['joint_state']['arm_2']
        with self.assertRaises(ValueError):
            bridge.convert_state(obs)

    def test_third_tcp_pose_is_exported_when_robot_supports_it(self):
        env = SimpleNamespace(robot_mode='tri_arm', robot=SimpleNamespace(
            get_third_tcp_pose=lambda: [.3, .2, .1, 1., 0., 0., 0.]))
        state = bridge.convert_state(observation_fixture(), task_env=env)
        self.assertIn('arm_2_tcp_pose', state)
        np.testing.assert_allclose(state['arm_2_tcp_pose'], [.3, .2, .1, 1., 0., 0., 0.])

    def test_conversion_does_not_mutate_input(self):
        obs = observation_fixture()
        before = copy.deepcopy(obs)
        bridge.robotwin_obs_to_xpolicylab(obs)
        np.testing.assert_array_equal(obs['joint_state']['arm_2'], before['joint_state']['arm_2'])
        self.assertEqual(obs['recording'], before['recording'])

    def test_schema_two_disabled_joint_modality_still_allows_ee_only_or_rgb_only(self):
        for ee_enabled in (True, False):
            with self.subTest(ee_enabled=ee_enabled):
                obs = observation_fixture()
                obs['joint_action'] = {}
                del obs['joint_state']
                del obs['control_target']
                if not ee_enabled:
                    obs['endpose'] = {}
                    del obs['ee_state']
                output = bridge.robotwin_obs_to_xpolicylab(obs)
                self.assertEqual(output['additional_info']['state_source'], 'unavailable')
                if ee_enabled:
                    np.testing.assert_allclose(output['state']['arm_2_ee_pose'], [.2,.2,.3,1.,0.,0.,0.])
                    np.testing.assert_allclose(output['state']['arm_2_ee_joint_state'], [.2])
                    self.assertNotIn('arm_2_joint_state',output['state'])
                else:
                    self.assertEqual(output['state'],{})

    def test_front_metadata_without_rgb_does_not_hide_observer_image(self):
        obs = observation_fixture()
        obs['observation']['front_camera'] = {'intrinsic_cv':np.eye(3)}
        obs['third_view_rgb'] = np.full((4,6,3),99,dtype=np.uint8)
        camera = bridge.convert_vision(obs)['cam_third_view']
        self.assertIn('color',camera)
        self.assertTrue(np.all(camera['color']==99))
        self.assertNotIn('intrinsic_matrix',camera)  # Do not attach another camera's calibration.

    def test_qpos_only_schema_two_keeps_measured_joints_without_poses(self):
        obs = observation_fixture()
        obs['endpose'] = {}
        del obs['ee_state']
        output = bridge.robotwin_obs_to_xpolicylab(obs)
        self.assertNotIn('arm_2_ee_pose',output['state'])
        np.testing.assert_allclose(output['state']['arm_2_joint_state'],[.3]*6)
        self.assertEqual(output['additional_info']['state_source'],'joint_state')


if __name__ == '__main__':
    unittest.main()
