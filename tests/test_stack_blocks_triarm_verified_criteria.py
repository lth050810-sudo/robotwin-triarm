import importlib.util
import unittest
import numpy as np


class TestFactoryCriteria(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('envs.task_support.stack_blocks_triarm.factory_criteria'),
                             'Task-local RoboFactory criteria are not implemented')
        from envs.task_support.stack_blocks_triarm import factory_criteria as criteria
        self.c = criteria
        self.spec = criteria.FactorySpec()

    def poses(self):
        matrices = np.tile(np.eye(4), (3, 1, 1))
        matrices[:, :3, 3] = [[0, -.08, .765], [0, -.08, .815], [0, -.08, .865]]
        return matrices

    def evaluate(self, poses=None, free=(True, True, True), no_arm_contact=True):
        return self.c.evaluate_stack(self.poses() if poses is None else poses,
                                     free=free, no_arm_contact=no_arm_contact,
                                     goal_xy=(0., -.08), table_z=.740, spec=self.spec)

    def test_scaled_official_dimensions(self):
        self.assertAlmostEqual(self.spec.xy_limit_m, np.sqrt(2)*.025+.00625)
        self.assertEqual(self.spec.z_tolerance_m, .00625)
        self.assertAlmostEqual(self.spec.goal_radius_m, .15)
        old = self.c.FactorySpec(side_m=.04)
        self.assertAlmostEqual(old.xy_limit_m, np.sqrt(2)*.02+.005)
        self.assertAlmostEqual(old.goal_radius_m, .12)

    def test_offset_rejected_by_old_precision_rule_is_allowed(self):
        poses = self.poses(); poses[1:, 0, 3] = .010
        self.assertTrue(self.evaluate(poses)['success'])

    def test_layer_boundaries_and_order(self):
        poses = self.poses(); poses[2, 0, 3] = .0417
        self.assertFalse(self.evaluate(poses)['success'])
        poses = self.poses(); poses[2, 2, 3] += .0063
        self.assertFalse(self.evaluate(poses)['success'])
        poses = self.poses()[[0, 2, 1]]
        self.assertFalse(self.evaluate(poses)['success'])

    def test_goal_and_airborne_stack_rejected(self):
        poses = self.poses(); poses[:, 0, 3] = .151
        self.assertFalse(self.evaluate(poses)['success'])
        poses = self.poses(); poses[:, 2, 3] += .1
        self.assertFalse(self.evaluate(poses)['success'])

    def test_all_grippers_really_released(self):
        self.assertFalse(self.evaluate(free=(True, True, False))['success'])
        self.assertFalse(self.evaluate(no_arm_contact=False)['success'])

    def test_nonfinite_input_rejected(self):
        poses = self.poses(); poses[1, 2, 3] = float('nan')
        with self.assertRaises(ValueError): self.evaluate(poses)

    def observe(self, monitor, step, poses=None):
        return monitor.observe(step, .004, self.poses() if poses is None else poses,
                               free=(True, True, True), no_arm_contact=True)

    def monitor(self):
        return self.c.ReleaseObservation(start_step=100, goal_xy=(0., -.08),
                                          table_z=.740, spec=self.spec)

    def test_half_second_observation_without_strict_velocity_or_drift_gates(self):
        monitor = self.monitor()
        for step in range(101, 225):
            poses = self.poses(); poses[1:, 0, 3] = .006 if step % 2 else -.006
            self.assertFalse(self.observe(monitor, step, poses))
        self.assertTrue(self.observe(monitor, 225))

    def test_collapse_at_end_and_duplicate_steps_never_pass(self):
        monitor = self.monitor()
        for step in range(101, 225): self.observe(monitor, step)
        poses = self.poses(); poses[2, 2, 3] = .765
        self.assertFalse(self.observe(monitor, 225, poses))
        for _ in range(200): self.assertFalse(self.observe(monitor, 225, poses))

    def test_gap_in_final_observation_requires_new_valid_tail(self):
        monitor = self.monitor()
        for step in range(101, 200): self.observe(monitor, step)
        self.assertFalse(self.observe(monitor, 225))
        with self.assertRaises(ValueError): self.observe(monitor, 224)
