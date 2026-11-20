"""Explicit first-held-motion setpoint contract; no policy authorization."""
import unittest
import numpy as np
import sys
sys.path.insert(0,'/root/robotwin-triarm/RoboTwin-src/tests')
import test_triarm_contact_controller as fixtures

class HoldingTests(unittest.TestCase):
    setUp=fixtures.ControllerTests.setUp
    contact=fixtures.ControllerTests.contact
    begin=fixtures.ControllerTests.begin
    add_finger_contact=fixtures.ControllerTests.add_finger_contact
    answer=fixtures.ControllerTests.answer
    def close(self):
        self.begin();self.add_finger_contact()
        second=self.entry['fingers'][1].entity
        point=np.asarray(self.profile['pads'][0][1]['triangles'][0]).mean(0)
        self.contacts.append(self.contact(second,self.target,point,[0,-1,0],[0,-.004,0]))
        for step in range(1,21):
            self.task._sim_step=step;self.manager.classify_current(self.answer())
        self.manager.finish_action(True)
        self.entry['art'].get_qpos=lambda:np.array([.0185,.0185])
        return dict(left_arm=dict(position=np.zeros((3,7)),velocity=np.zeros((3,7))))
    def test_entire_close_retains_calibrated_one_newton_force(self):
        self.close();self.assertEqual(self.entry['joints'][0][0].limit,1.)
    def test_first_held_motion_includes_centered_grip_without_resampling_arm(self):
        original=self.close();control=self.manager.begin_action(None,original)
        self.assertIn('left_gripper',control)
        self.assertIs(control['left_arm'],original['left_arm'])
        grip=control['left_gripper'];self.assertEqual(grip['num_step'],1)
        self.assertAlmostEqual(grip['result'][0]*.04,.0165,places=7)
        self.assertEqual(self.entry['joints'][0][0].limit,3.)
        self.manager.validate_controls(control,policy=False)
    def test_first_hold_cannot_overwrite_an_external_gripper_command(self):
        control=self.close();control['left_gripper']=dict(result=[1.],num_step=1,per_step=0.)
        with self.assertRaises(ValueError):self.manager.begin_action(None,control)
        self.assertEqual(self.entry['joints'][0][0].limit,1.)
    def test_excess_measured_jaw_asymmetry_is_not_silently_recentred(self):
        control=self.close();self.entry['art'].get_qpos=lambda:np.array([.018,.020])
        with self.assertRaises(ValueError):self.manager.begin_action(None,control)
    def test_authorized_hold_command_cannot_be_replayed_after_action(self):
        control=self.manager.begin_action(None,self.close())
        self.manager.finish_action(True)
        with self.assertRaises(ValueError):self.manager.validate_controls(control,policy=False)
    def test_policy_cannot_use_internally_prepared_hold_command(self):
        control=self.manager.begin_action(None,self.close())
        with self.assertRaises(ValueError):self.manager.validate_controls(control,policy=True)
    def test_later_motion_does_not_reset_measured_grasp_reference(self):
        control=self.close();first=self.manager.begin_action(None,control)
        self.assertIn('left_gripper',first);relative=self.entry['relative'].copy()
        self.manager.finish_action(True);second=self.manager.begin_action(None,control)
        self.assertNotIn('left_gripper',second)
        np.testing.assert_array_equal(self.entry['relative'],relative)

if __name__=='__main__':unittest.main(verbosity=2)
