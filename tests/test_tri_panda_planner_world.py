import unittest
import numpy as np
import transforms3d as t3d
from envs.robot.panda_planner_world import boxes_in_base

class PandaPlannerWorldTests(unittest.TestCase):
    def test_same_real_table_in_all_three_base_frames(self):
        pose=np.eye(4);pose[:3,3]=[.03,-.02,.715]
        for xyz,yaw in [([-.65,0,.75],0),([.65,0,.75],np.pi),([0,.65,.75],-np.pi/2)]:
            base=np.eye(4);base[:3,3]=xyz;base[:3,:3]=t3d.euler.euler2mat(0,0,yaw)
            world=boxes_in_base(base,[('table_top',[1.2,.7,.05],pose)])
            box=world['cuboid']['table_top'];local=np.eye(4)
            local[:3,:3]=t3d.quaternions.quat2mat(box['pose'][3:]);local[:3,3]=box['pose'][:3]
            np.testing.assert_allclose(base@local,pose,atol=1e-12)
            self.assertEqual(box['dims'],[1.2,.7,.05])
            self.assertAlmostEqual((base@local)[2,3]+box['dims'][2]/2,.74)
    def test_invalid_geometry_does_not_make_empty_world(self):
        for boxes in ([],[('x',[1,1,0],np.eye(4))],[('x',[1,1,1],np.full((4,4),np.nan))]):
            with self.assertRaises(ValueError):boxes_in_base(np.eye(4),boxes)
    def test_duplicate_boxes_fail_closed(self):
        box=('same',[1,1,1],np.eye(4))
        with self.assertRaises(ValueError):boxes_in_base(np.eye(4),[box,box])

if __name__=='__main__':unittest.main()
