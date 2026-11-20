import importlib
import unittest
from types import SimpleNamespace

class TrackingTests(unittest.TestCase):
    def module(self):
        try:return importlib.import_module('envs.task_support.stack_blocks_triarm.tracking')
        except ModuleNotFoundError:self.fail('Missing measured-versus-target diagnostic')
    def fixture(self):
        def joint(name,target):return SimpleNamespace(get_name=lambda:name,get_drive_target=lambda:[target])
        a,b,g=joint('a',.5),joint('b',-.2),joint('grip',.01)
        art=SimpleNamespace(get_active_joints=lambda:[g,b,a],get_qpos=lambda:[.01,-.3,.4],get_qvel=lambda:[0.,.02,.03])
        return art,[a,b]
    def test_selects_arm_order_not_articulation_or_gripper_order(self):
        art,joints=self.fixture();r=self.module().read_arm_tracking(art,joints)
        self.assertEqual(r['joint_names'],['a','b'])
        self.assertEqual(r['joint_indices'],[2,1])
        self.assertEqual(r['measured'],[.4,-.3])
        self.assertEqual(r['target'],[.5,-.2])
        for value in r['target_minus_measured']:self.assertAlmostEqual(value,.1)
    def test_diagnostic_does_not_write_drives_or_step_physics(self):
        art,joints=self.fixture();before=list(art.get_qpos())
        self.module().read_arm_tracking(art,joints)
        self.assertEqual(list(art.get_qpos()),before)
    def test_missing_joint_identity_rejects(self):
        art,joints=self.fixture();joints.append(SimpleNamespace(get_name=lambda:'missing'))
        with self.assertRaises(ValueError):self.module().read_arm_tracking(art,joints)
    def test_nonfinite_target_rejects(self):
        art,joints=self.fixture();joints[0].get_drive_target=lambda:[float('nan')]
        with self.assertRaises(ValueError):self.module().read_arm_tracking(art,joints)

if __name__=='__main__':unittest.main()
