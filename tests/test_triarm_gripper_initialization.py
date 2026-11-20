"""Initial physical finger state must match configured open drives, without stepping."""
import copy
import importlib.util
import os
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class Joint:
    def __init__(self, name):
        self.name = name
        self.target = .012
        self.velocity = .3
        self.limits = np.array([[-1., 1.]])

    def get_name(self): return self.name
    def get_limits(self): return self.limits
    def set_drive_target(self, v): self.target = v
    def set_drive_velocity_target(self, v): self.velocity = v


class Body:
    def __init__(self):
        self.joints = [Joint(n) for n in ('follower', 'arm', 'base', 'other')]
        self.q = np.array([0., .1, 0., .27])
        self.writes = 0

    def get_active_joints(self): return self.joints
    def get_qpos(self): return self.q.copy()
    def set_qpos(self, q): self.q = np.array(q); self.writes += 1


class GripperInitialization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(os.environ.get('ROBOTWIN_GRIPPER_TEST_SOURCE', str(ROOT/'envs/robot/triarm_robot.py')))
        spec = importlib.util.spec_from_file_location('envs.robot.gripper_init_subject', source)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def robot(self):
        r = object.__new__(self.module.TriArmRobot)
        r.third_entity = Body()
        r.third_arm_joints_name = ['arm']
        r.third_gripper_name = {'base': 'base', 'mimic': [('follower', -1., .01)]}
        r.third_gripper_scale = [-.01, .04]
        r.third_gripper_val = 0.
        r._third_initial_gripper_applied = False
        return r

    def snapshot(self, r):
        return (r.third_entity.q.tolist(), [(j.target, j.velocity) for j in r.third_entity.joints],
                r.third_entity.writes, r.third_gripper_val)

    def assert_invalid(self, r):
        before = self.snapshot(r)
        with self.assertRaises(ValueError): r._initialize_third_gripper_open()
        self.assertEqual(self.snapshot(r), before)
        self.assertFalse(r._third_initial_gripper_applied)

    def test_open_measured_and_target_follow_name_and_mimic_mapping(self):
        r = self.robot(); config = copy.deepcopy(r.third_gripper_name)
        r._initialize_third_gripper_open()
        np.testing.assert_allclose(r.third_entity.q, [-.03, .1, .04, .27], atol=1e-15)
        np.testing.assert_allclose([j.target for j in r.third_entity.joints], [-.03, .012, .04, .012], atol=1e-15)
        self.assertEqual([j.velocity for j in r.third_entity.joints], [0., .3, 0., .3])
        self.assertEqual(r.third_gripper_val, 1.)
        self.assertEqual(r.third_gripper_name, config)

    def test_open_value_comes_from_configuration(self):
        r = self.robot(); r.third_gripper_scale = [-.02, .06]
        r._initialize_third_gripper_open()
        np.testing.assert_allclose(r.third_entity.q, [-.05, .1, .06, .27], atol=1e-15)

    def test_no_mimic_is_supported(self):
        r = self.robot(); r.third_gripper_name['mimic'] = []
        r._initialize_third_gripper_open()
        np.testing.assert_allclose(r.third_entity.q, [0., .1, .04, .27])

    def test_invalid_mapping_does_not_partially_write(self):
        for name in ('missing', 'base', 'arm'):
            r = self.robot(); r.third_gripper_name['mimic'] = [(name, 1., 0.)]
            with self.subTest(name=name): self.assert_invalid(r)
        r = self.robot(); r.third_entity.joints[0].name = 'base'; self.assert_invalid(r)

    def test_invalid_scale_or_mimic_value_does_not_write(self):
        for scale in ([0., float('nan')], [0., float('inf')], [0.], [False, .04], [.04, .04]):
            r = self.robot(); r.third_gripper_scale = scale
            with self.subTest(scale=scale): self.assert_invalid(r)
        for value in (float('nan'), float('inf'), True, '.1'):
            for index in (1, 2):
                r = self.robot(); item = list(r.third_gripper_name['mimic'][0]); item[index] = value
                r.third_gripper_name['mimic'] = [item]
                with self.subTest(value=value, index=index): self.assert_invalid(r)

    def test_out_of_range_follower_does_not_write_base(self):
        r = self.robot(); r.third_entity.joints[0].limits = np.array([[0., .05]])
        self.assert_invalid(r)

    def test_invalid_actual_state_does_not_write(self):
        for q in (np.array([0., 0.]), np.array([0., float('nan'), 0., 0.])):
            r = self.robot(); r.third_entity.q = q
            with self.assertRaises(ValueError): r._initialize_third_gripper_open()
            self.assertEqual(r.third_entity.writes, 0)

    def test_cannot_teleport_existing_gripper_again(self):
        r = self.robot(); r._initialize_third_gripper_open(); before = self.snapshot(r)
        with self.assertRaises(RuntimeError): r._initialize_third_gripper_open()
        self.assertEqual(self.snapshot(r), before)

    def test_float32_open_endpoints_use_simulator_precision_for_state_and_drives(self):
        r = self.robot()
        r.third_entity.joints[0].limits = np.array([[-.03, 0.]], dtype=np.float32)
        r.third_entity.joints[2].limits = np.array([[0., .04]], dtype=np.float32)
        r._initialize_third_gripper_open()
        # These are the exact float32 endpoint values read by the simulator.
        self.assertEqual(r.third_entity.q[0], -0.029999999329447746)
        self.assertEqual(r.third_entity.q[2], 0.03999999910593033)
        self.assertEqual(r.third_entity.joints[0].target, r.third_entity.q[0])
        self.assertEqual(r.third_entity.joints[2].target, r.third_entity.q[2])

    def test_descending_close_open_and_negative_mimic_are_valid(self):
        r = self.robot(); r.third_gripper_scale = [.01, -.06]
        r.third_gripper_name['mimic'] = [('follower', -1., 0.)]
        r.third_entity.joints[0].limits = np.array([[0., .06]], dtype=np.float32)
        r.third_entity.joints[2].limits = np.array([[-.06, .01]], dtype=np.float32)
        r._initialize_third_gripper_open()
        self.assertEqual(r.third_entity.q[0], 0.05999999865889549)
        self.assertEqual(r.third_entity.q[2], -0.05999999865889549)
        self.assertEqual(r.third_gripper_val, 1.)

    def test_first_representable_value_outside_float32_limits_is_rejected(self):
        for edge, direction, scale in ((.04, np.inf, [0., .04]), (-.06, -np.inf, [.01, -.06])):
            r = self.robot(); r.third_gripper_name['mimic'] = []
            r.third_entity.joints[2].limits = np.array([[-.06, .04]], dtype=np.float32)
            outside = float(np.nextafter(np.float32(edge), np.float32(direction)))
            scale[1] = outside; r.third_gripper_scale = scale
            with self.subTest(outside=outside): self.assert_invalid(r)

    def test_targets_represented_inside_limits_do_not_expand_native_limits(self):
        r = self.robot()
        for j in r.third_entity.joints: j.limits = np.array([[-.03, .04]], dtype=np.float32)
        before = [j.limits.copy() for j in r.third_entity.joints]
        r._initialize_third_gripper_open()
        for j, original in zip(r.third_entity.joints, before): np.testing.assert_array_equal(j.limits, original)
        for i in (0, 2):
            self.assertGreaterEqual(r.third_entity.q[i], float(before[i][0, 0]))
            self.assertLessEqual(r.third_entity.q[i], float(before[i][0, 1]))


if __name__ == '__main__': unittest.main()
