import unittest
import numpy as np
from tests import test_triarm_contact_local_motion as fixtures
from envs.robot.triarm_parallel_alignment import plan_alignment

class AlignmentTests(unittest.TestCase):
    setUp=fixtures.LocalMotionTests.setUp
    def test_bounded_rotation_exact_start_stop_no_live_writes(self):
        result=plan_alignment(self.task,self.entry)
        self.assertEqual(result['position'].shape,(251,6))
        np.testing.assert_allclose(result['position'][:,:3],np.tile([0,0,1],(251,1)),atol=2e-7)
        self.assertAlmostEqual(result['position'][-1,5],.02,places=6)
        np.testing.assert_array_equal(result['velocity'][[0,-1]],np.zeros((2,6)))
        np.testing.assert_array_equal(self.live,self.q);self.assertEqual(self.task._sim_step,100)
    def test_actual_limit_or_ik_error_rejects_without_clipping(self):
        self.limits[5,1]=.01
        with self.assertRaises(ValueError):plan_alignment(self.task,self.entry)
        self.mode='ik_fail'
        with self.assertRaises(ValueError):plan_alignment(self.task,self.entry)
    def test_recorded_path_revalidated_and_tampering_rejected(self):
        saved=plan_alignment(self.task,self.entry);count=self.calls
        result=plan_alignment(self.task,self.entry,recorded=saved)
        np.testing.assert_array_equal(result['position'],saved['position']);self.assertEqual(self.calls,count)
        saved['position'][120,0]+=.002
        with self.assertRaises(ValueError):plan_alignment(self.task,self.entry,recorded=saved)
    def test_wrong_contact_state_or_motion_of_live_scene_rejected(self):
        self.entry['record'].state='FREE'
        with self.assertRaises(ValueError):plan_alignment(self.task,self.entry)
        self.entry['record'].state='HELD';self.mode='scene_step'
        with self.assertRaises(ValueError):plan_alignment(self.task,self.entry)

if __name__=='__main__':unittest.main(verbosity=2)
