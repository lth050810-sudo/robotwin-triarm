"""Pin actual start/space failure contracts without creating a GPU scene."""
import unittest
import numpy as np
from triarm_backend_adapter import prepare_start, planning_fixed_indices
from triarm_backend_adapter import plan_joint_candidate, plan_pose_candidate


class StartBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.q = np.array([.2, -1.2465818377549454e-9, .04])
        self.bounds = np.array([[-2., 2.], [0., 3.14], [0., .05]])

    def test_real_residual_is_explicitly_recorded_without_changing_input(self):
        original = self.q.copy()
        try:
            result = prepare_start(self.q, self.bounds, [0, 1], [0, 1])
        except ValueError as error:
            self.fail('Measured residual blocked instead of explicitly represented: '+str(error))
        np.testing.assert_array_equal(self.q, original)
        np.testing.assert_array_equal(result['raw_start'], original)
        self.assertEqual(result['model_start'][1], 0.)
        self.assertEqual(result['corrections'][0]['delta'], -original[1])
        np.testing.assert_array_equal(result['start_segment'][0], original)
        self.assertTrue(result['requires_start_segment_validation'])
        self.assertFalse(result['execution_authorized'])

    def test_outside_planning_space_indices_never_reach_native_fixed_joint_api(self):
        self.assertEqual(planning_fixed_indices(8, [0, 1, 2, 3, 4, 5]), [])
        self.assertEqual(planning_fixed_indices(38, [6, 14, 18, 22, 26, 30]), [])

    def test_larger_violation_is_rejected(self):
        self.q[1] = -1.01e-8
        with self.assertRaises(ValueError):
            prepare_start(self.q, self.bounds, [0, 1], [0, 1])

    def test_nonrequested_joint_is_never_normalized(self):
        self.q[1] = 0.; self.q[2] = -1e-10
        with self.assertRaises(ValueError):
            prepare_start(self.q, self.bounds, [0, 1], [0, 1])

    def test_upper_boundary_and_exact_cap(self):
        self.q[1] = 3.14+5e-9
        result = prepare_start(self.q, self.bounds, [0, 1], [0, 1])
        self.assertEqual(result['model_start'][1], 3.14)
        self.assertLess(result['corrections'][0]['delta'], 0)
        self.q[1] = -1e-8
        self.assertEqual(prepare_start(self.q, self.bounds, [0, 1], [0, 1])['model_start'][1], 0.)

    def test_prismatic_residual_is_not_treated_as_radians(self):
        with self.assertRaises(ValueError):
            prepare_start(self.q, self.bounds, [0, 1], [0])

    def test_valid_start_stays_exact_and_output_does_not_alias_input(self):
        self.q[1] = .1
        result = prepare_start(self.q, self.bounds, [0, 1], [0, 1])
        self.assertEqual(result['corrections'], [])
        self.assertFalse(result['requires_start_segment_validation'])
        self.q[1] = .2
        self.assertEqual(result['raw_start'][1], .1)
        with self.assertRaises(ValueError):
            result['model_start'][1] = .5

    def test_invalid_numbers_and_shapes_reject(self):
        for q, bounds in (([0., np.nan, .04], self.bounds),
                          ([0., np.inf, .04], self.bounds),
                          ([0., .1], self.bounds),
                          ([0., .1, .04], [[-2, 2], [1, 0], [0, .05]]),
                          ([0., .1, .04], [[-2, 2], [0, np.nan], [0, .05]])):
            with self.subTest(q=q, bounds=bounds), self.assertRaises(ValueError):
                prepare_start(q, bounds, [0, 1], [0, 1])

    def test_invalid_mapping_rejects_before_native_boundary(self):
        for indices in ([], [1, 1], [-1], [3], [.5], [True]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                planning_fixed_indices(3, indices)


class ModelDouble:
    def __init__(self, q): self.q = q.copy()
    def get_qpos(self): return self.q.copy()
    def set_qpos(self, q, full=True): self.q = np.array(q, copy=True)


class BackendDouble:
    """Isolate call/restore/error contracts; real planning is tested separately."""
    def __init__(self, q):
        self.robot = ModelDouble(q)
        self.move_group_joint_indices = [1, 3]
        self.calls = 0
        self.mode = None
        self.goal = None
        self.ik_mask = None
    def plan_qpos(self, goals, current, **kwargs):
        self.calls += 1
        if kwargs['fixed_joint_indices'] or kwargs['fix_joint_limits']:
            raise RuntimeError('Unsafe native index/implicit clipping request')
        self.robot.set_qpos(goals[0], full=True)
        if self.mode == 'exception': raise RuntimeError('Backend interrupted')
        if self.mode == 'mutate_idle': self.robot.q[2] += .1
        positions = np.stack([current[self.move_group_joint_indices], goals[0][self.move_group_joint_indices]])
        if self.mode == 'alter_start': positions[0, 0] += .01
        if self.mode == 'nan': positions[1, 0] = np.nan
        if self.mode == 'wrong_shape': positions = positions[:, :1]
        return dict(status='Failed' if self.mode == 'rejected' else 'Success', position=positions,
                    velocity=np.zeros_like(positions), time=np.array([0., .1]))
    def IK(self, goal_in_base, q, mask, **kwargs):
        self.ik_mask = mask.copy()
        goal = self.goal.copy()
        if self.mode == 'bad_ik': goal[2] += .01
        if self.mode == 'roundoff_ik': goal[2] += np.finfo(float).eps
        if self.mode == 'small_drift_ik': goal[2] += 1e-10
        # Actual SDK updates the selected move group in the shadow world, while
        # its returned full vector may have undergone angle wrapping.
        world_q = self.robot.get_qpos()
        world_q[self.move_group_joint_indices] = goal[self.move_group_joint_indices]
        self.robot.set_qpos(world_q, full=True)
        return 'Success', goal


class CandidateContractTests(unittest.TestCase):
    def setUp(self):
        self.q = np.array([.1, -1.2465818377549454e-9, .3, .4])
        self.bounds = np.array([[-1, 1], [0, 1], [-1, 1], [-1, 1]], dtype=float)
        self.goal = self.q.copy(); self.goal[1] = .001; self.goal[3] = .43
        self.planner = BackendDouble(self.q)

    def plan(self, **kwargs):
        return plan_joint_candidate(self.planner, self.q, self.goal, self.bounds, [1, 3], [1, 3], **kwargs)

    def test_candidate_preserves_raw_segment_idle_joints_and_restores_shadow(self):
        result = self.plan()
        self.assertEqual(result['status'], 'candidate')
        self.assertFalse(result['execution_authorized'])
        self.assertTrue(result['requires_trajectory_validation'])
        np.testing.assert_array_equal(result['start_segment'][0], self.q)
        self.assertEqual(result['start_segment'][1, 1], 0.)
        np.testing.assert_array_equal(result['position_full'][:, [0, 2]], [[.1, .3], [.1, .3]])
        np.testing.assert_array_equal(self.planner.robot.get_qpos(), self.q)

    def test_backend_exception_restores_state(self):
        self.planner.mode = 'exception'
        with self.assertRaisesRegex(RuntimeError, 'interrupted'): self.plan()
        np.testing.assert_array_equal(self.planner.robot.get_qpos(), self.q)

    def test_backend_corrupt_or_rejected_result_never_becomes_candidate(self):
        for mode in ('mutate_idle', 'alter_start', 'nan', 'wrong_shape', 'rejected'):
            self.planner.mode = mode
            with self.subTest(mode=mode), self.assertRaises(ValueError): self.plan()
            np.testing.assert_array_equal(self.planner.robot.get_qpos(), self.q)

    def test_goal_cannot_change_idle_joint_or_be_normalized(self):
        for index, value in ((2, .31), (1, -1e-9), (1, np.nan)):
            old = self.goal.copy(); self.goal[index] = value
            with self.subTest(index=index, value=value), self.assertRaises(ValueError): self.plan()
            self.goal = old
        self.assertEqual(self.planner.calls, 0)

    def test_unknown_constraint_is_rejected_before_backend(self):
        with self.assertRaisesRegex(ValueError, 'UNSUPPORTED_CONSTRAINT'):
            self.plan(constraint_pose=[1, 0, 0, 0, 0, 0])
        self.assertEqual(self.planner.calls, 0)

    def test_mapping_mismatch_and_invalid_budgets_reject(self):
        self.planner.move_group_joint_indices = [3, 1]
        with self.assertRaises(ValueError): self.plan()
        self.planner.move_group_joint_indices = [1, 3]
        for kwargs in ({'planning_time': 0}, {'time_step': np.nan}, {'time_step': -.1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError): self.plan(**kwargs)
        self.assertEqual(self.planner.calls, 0)

    def test_pose_query_masks_nonrequested_joints_and_keeps_raw_start(self):
        self.planner.goal = self.goal.copy()
        result = plan_pose_candidate(self.planner, self.q, object(), self.bounds, [1, 3], [1, 3])
        np.testing.assert_array_equal(self.planner.ik_mask, [True, False, True, False])
        np.testing.assert_array_equal(result['raw_start'], self.q)
        np.testing.assert_array_equal(self.planner.robot.get_qpos(), self.q)

    def test_ik_cannot_mutate_other_arm(self):
        self.planner.goal = self.goal.copy(); self.planner.mode = 'bad_ik'
        with self.assertRaisesRegex(ValueError, 'IK changed'):
            plan_pose_candidate(self.planner, self.q, object(), self.bounds, [1, 3], [1, 3])
        self.assertEqual(self.planner.calls, 0)
        np.testing.assert_array_equal(self.planner.robot.get_qpos(), self.q)

    def test_unused_ik_roundoff_is_discarded_without_moving_frozen_joints(self):
        self.planner.goal = self.goal.copy(); self.planner.mode = 'roundoff_ik'
        try:
            result = plan_pose_candidate(self.planner, self.q, object(), self.bounds, [1, 3], [1, 3])
        except ValueError as error:
            self.fail('Floating-point round trip in unused IK output blocked candidate: '+str(error))
        self.assertEqual(result['ik_discarded_fixed_roundoff'][0]['joint_index'], 2)
        np.testing.assert_array_equal(result['position_full'][:, 2], [.3, .3])
        np.testing.assert_array_equal(self.planner.robot.get_qpos(), self.q)

    def test_masked_drift_above_double_roundoff_is_rejected(self):
        self.planner.goal = self.goal.copy(); self.planner.mode = 'small_drift_ik'
        with self.assertRaisesRegex(ValueError, 'IK changed'):
            plan_pose_candidate(self.planner, self.q, object(), self.bounds, [1, 3], [1, 3])
        self.assertEqual(self.planner.calls, 0)


if __name__ == '__main__': unittest.main(verbosity=2)
