"""Robot-only native feedback anchors; no object pose fixtures."""
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.rgbd_prefix_kinematics import PandaKinematics

ROOT=Path(__file__).resolve().parents[1]
BASES=[[-.65,0.,.75,1.,0.,0.,0.],[.65,0.,.75,0.,0.,0.,1.],[0.,.65,.75,2**-.5,0.,0.,-2**-.5]]
Q=[[.17112044990062714,.3851454257965088,.04467833787202835,-2.6054179668426514,-.11080098897218704,2.989267110824585,1.1075103282928467],
   [-.200910285115242,.3843638598918915,-.024823041632771492,-2.6064045429229736,.06172507256269455,2.9903411865234375,.5004911422729492],
   [.014949429780244827,.7306589484214783,-.014607378281652927,-1.8653275966644287,.018777266144752502,2.5959112644195557,.7734496593475342]]
EE=[[-.23987776927925944,.10014712138684176,.9107686662504564],
    [.23987023656140954,.09991279388926881,.9108009719551926],
    [.00012754543144764198,.019877005958744174,.9108815574018808]]

def model():
    return PandaKinematics((ROOT/'assets/embodiments/franka-panda/panda.urdf').read_text(),BASES)


class KinematicsTest(unittest.TestCase):
    def test_all_three_base_frames_match_independent_native_robot_feedback(self):
        m=model()
        for i in range(3):np.testing.assert_allclose(m.forward(Q[i],i)[:3,3],EE[i],atol=4e-7,rtol=0)

    def test_local_five_mm_lift_keeps_orientation_and_has_no_large_joint_excursion(self):
        m=model()
        for i in range(3):
            start=m.forward(Q[i],i);target=start.copy();target[2,3]+=.005
            q=m.solve(Q[i],target,i);end=m.forward(q,i)
            np.testing.assert_allclose(end[:3,3]-start[:3,3],[0.,0.,.005],atol=2e-6,rtol=0)
            self.assertLess(Rotation.from_matrix(end[:3,:3]@start[:3,:3].T).magnitude(),2e-5)
            self.assertLess(np.max(np.abs(q-Q[i])),.03)
            # Check the interior of the executed joint segment, not just IK endpoints.
            for phase in (.25,.5,.75):
                mid=m.forward(np.array(Q[i])*(1-phase)+q*phase,i)
                self.assertLess(np.linalg.norm(mid[:2,3]-start[:2,3]),.0001)
                self.assertLess(Rotation.from_matrix(mid[:3,:3]@start[:3,:3].T).magnitude(),.0002)

    def test_large_or_nonfinite_target_is_rejected_without_relaxing_joint_limits(self):
        m=model();t=m.forward(Q[0],0);t[0,3]+=.2
        with self.assertRaises(ValueError):m.solve(Q[0],t,0)
        t[0,3]=np.nan
        with self.assertRaises(ValueError):m.solve(Q[0],t,0)

if __name__=='__main__':unittest.main()
