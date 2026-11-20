import unittest
from types import SimpleNamespace
import numpy as np
from test_eval_bridge_observation import bridge, observation_fixture


class EvalBridgeActionTest(unittest.TestCase):
    def convert(self, action, *, tri=True, legacy=False, kind='joint', obs=None):
        return bridge.xpolicylab_action_to_robotwin(action, action_type=kind,
            current_observation=obs if obs is not None else observation_fixture(tri, legacy))

    def test_three_arm_dictionary_joint_order_and_grippers(self):
        flat, kind = self.convert(dict(left_arm_joint_state=[.01]*6, left_ee_joint_state=[.1],
            right_arm_joint_state=[.02]*6, right_ee_joint_state=[.2],
            arm_2_joint_state=[.03]*6, arm_2_ee_joint_state=[.3]))
        self.assertEqual(kind, 'qpos')
        np.testing.assert_allclose(flat, [.01]*6+[.1]+[.02]*6+[.2]+[.03]*6+[.3])

    def test_omitted_arm_and_grippers_hold_applied_targets_not_actual_aperture(self):
        flat, _ = self.convert({'arm_2_joint_state': [.05]*6})
        np.testing.assert_allclose(flat, [.4]*6+[0.]+[.5]*6+[0.]+[.05]*6+[0.])

    def test_legacy_omissions_keep_old_cached_target_values(self):
        for tri in (False, True):
            with self.subTest(tri=tri):
                flat, _ = self.convert({'left_gripper': .25}, tri=tri, legacy=True)
                expected = [.7]*6+[.25]+[.8]*6+[1.] + ([.9]*6+[1.] if tri else [])
                np.testing.assert_allclose(flat, expected)

    def test_ee_dictionary_routes_three_poses_and_applied_gripper_hold(self):
        pose = [.11, .22, .33, 1., 0., 0., 0.]
        flat, kind = self.convert({'action_type': 'ee', 'arm_2_ee_pose': pose})
        self.assertEqual(kind, 'ee')
        np.testing.assert_allclose(flat, [0., .2, .3, 1., 0., 0., 0., 0.,
                                         .1, .2, .3, 1., 0., 0., 0., 0.] + pose + [0.])

    def test_numeric_dimensions_and_values_are_checked_before_execution(self):
        invalid = [np.zeros(14), np.zeros(22), np.zeros((3,7)), np.full(21, np.nan),
                   np.array([0.]*6+[1.1]+[0.]*14)]
        for value in invalid:
            with self.subTest(shape=value.shape):
                with self.assertRaises(ValueError):
                    self.convert(value)
        for tri, size in ((False,14),(True,21)):
            expected = np.zeros(size)
            flat, _ = self.convert(expected, tri=tri)
            np.testing.assert_array_equal(flat, expected)

    def test_wrong_joint_dictionary_size_and_nonfinite_values_are_rejected(self):
        for action in ({'arm_2_joint_state':[0.]*5}, {'left_arm_joint_state':[float('nan')]*6},
                       {'arm_2_gripper':-0.1}, {'right_gripper':[.1,.2]}):
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    self.convert(action)

    def test_zero_quaternion_and_bad_ee_size_are_rejected(self):
        for action in ({'arm_2_ee_pose':[0.]*7}, {'arm_2_ee_pose':[0.]*6}, np.zeros(24)):
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    self.convert(action,kind='ee')

    def test_dual_aliases_and_sixteen_dimensional_ee_remain_supported(self):
        flat, _ = self.convert({'arm_joint_state':[.03]*6, 'ee_joint_state':.5},tri=False,legacy=True)
        np.testing.assert_allclose(flat,[.03]*6+[.5]+[.8]*6+[1.])
        flat, kind = self.convert({'ee_pose':[.1,.2,.3,1.,0.,0.,0.]},tri=False,kind='ee')
        self.assertEqual(flat.shape,(16,))
        self.assertEqual(kind,'ee')

    def test_third_arm_action_in_dual_environment_is_not_silently_discarded(self):
        with self.assertRaises(ValueError):
            self.convert({'arm_2_joint_state':[.1]*6},tri=False)

    def test_applied_target_missing_field_does_not_fall_back_to_legacy_cache(self):
        obs = observation_fixture()
        del obs['control_target']['arm_2_gripper']
        with self.assertRaises((ValueError, KeyError)):
            self.convert({'arm_2_joint_state':[.1]*6},obs=obs)

    def test_layout_comes_from_environment_even_if_third_observation_is_missing(self):
        with self.assertRaises(ValueError):
            bridge.xpolicylab_action_to_robotwin(np.zeros(14), action_type='joint',
                current_observation=observation_fixture(tri=False), task_env=SimpleNamespace(robot_mode='tri_arm'))

    def test_joint_dimensions_follow_observation_not_fixed_six(self):
        obs = observation_fixture(tri=False)
        for group in ('joint_action','joint_state','control_target'):
            obs[group]['left_arm'] = np.zeros(7)
        flat, _ = self.convert({'left_arm_joint_state':[.1]*7},tri=False,obs=obs)
        np.testing.assert_allclose(flat,[.1]*7+[0.]+[.5]*6+[0.])

    def test_action_chunks_keep_dictionary_rows_and_numeric_rows(self):
        for response in ({'actions':[{'arm_2_gripper':.2},{'arm_2_gripper':.4}]},
                         np.zeros((2,21)), [[0.]*21,[0.]*21]):
            chunk=bridge.normalize_action_chunk(response)
            self.assertEqual(len(chunk),2)
            self.assertEqual(self.convert(chunk[0])[0].shape,(21,))


if __name__ == '__main__':
    unittest.main()
