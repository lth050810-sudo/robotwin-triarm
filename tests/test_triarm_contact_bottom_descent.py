"""Translate an upright held block onto its registered support without twisting."""
import sys,unittest
from types import SimpleNamespace as NS
import numpy as np
import sapien
sys.path.insert(0,'/root/robotwin-triarm/RoboTwin-src/tests')
import test_triarm_contact_controller as fixtures

class BottomDescentTests(unittest.TestCase):
    setUp=fixtures.ControllerTests.setUp
    contact=fixtures.ControllerTests.contact
    def prepare(self):
        self.target=self.actors[2];self.entry=self.manager.entries[id(self.target)]
        self.contacts=[self.contact(self.target,self.table,[0,0,.74],[0,0,1],[0,0,.001962])]
        token=self.manager.issue_grasp(self.target,'arm_2')
        self.manager.begin_action(token,{'third_gripper':dict(result=[0.]*300,num_step=300,per_step=0.)})
        for step in range(1,21):self.manager.book.observe(self.target,step=step,dt=.004,bilateral=True,separated=False,stable=True)
        self.task._sim_step=20;self.manager.finish_action(True)
        self.task.SURFACE_Z=.74;self.task.GOALS=[(.1,.2)]*3;self.task.ZONE_HALF=np.array([.12,.1]);self.task.sort_zones=[self.table]*3
        self.goal=[.1,.2,.740947,1,0,0,0];self.task.get_sort_target=lambda tag:self.goal
        place,_=self.manager.issue_place(self.target,'arm_2',self.goal);self.manager.begin_action(place,{});self.manager.finish_action(True)
        self.target.pose=sapien.Pose([.02,.03,.840947],[.5,.5,.5,.5])
        self.ee=np.array([.3,.4,.9,1.,0.,0.,0.]);self.task.get_arm_pose=lambda tag:self.ee.copy()
        self.task.get_place_pose=lambda *a,**kw:[9.,9.,9.,0.,1.,0.,0.]
        token=self.manager.issue_descent(self.target,'arm_2',self.goal)
        return NS(action='move',arm_tag=NS(canonical='arm_2'),target_pose=[0,0,0,1,0,0,0],args={'_controlled_contact':token})
    def test_translated_object_bottom_and_xy_match_registered_support(self):
        action=self.prepare();before=self.target.pose.to_transformation_matrix().copy()
        result=self.manager.prepare_action(action);delta=np.array(result.target_pose[:3])-self.ee[:3]
        moved=self.manager._corners(self.entry)+delta
        self.assertAlmostEqual(moved[:,2].min(),.74,places=7)
        np.testing.assert_allclose(before[:2,3]+delta[:2],self.goal[:2],atol=1e-7)
        np.testing.assert_array_equal(self.target.pose.to_transformation_matrix(),before)
        np.testing.assert_array_equal(result.target_pose[3:],self.ee[3:])
        self.assertEqual(action.target_pose,[0,0,0,1,0,0,0])
    def test_small_allowed_tilt_uses_lowest_corner_not_nominal_origin_height(self):
        action=self.prepare()
        self.target.pose=sapien.Pose([.02,.03,.840947])*sapien.Pose(q=[np.cos(.01),np.sin(.01),0,0])*sapien.Pose(q=[.5,.5,.5,.5])
        result=self.manager.prepare_action(action);delta=np.array(result.target_pose[:3])-self.ee[:3]
        self.assertAlmostEqual((self.manager._corners(self.entry)+delta)[:,2].min(),.74,places=7)
    def test_non_upright_block_cannot_claim_translation_only_placement(self):
        action=self.prepare();self.target.pose=sapien.Pose([.02,.03,.84])
        with self.assertRaises(ValueError):self.manager.prepare_action(action)
    def test_nonfinite_measured_ee_pose_rejected(self):
        action=self.prepare();self.ee[0]=float('nan')
        with self.assertRaises(ValueError):self.manager.prepare_action(action)
    def test_wrong_arm_token_cannot_use_translation_branch(self):
        action=self.prepare();action.arm_tag=NS(canonical='arm_0')
        with self.assertRaises(ValueError):self.manager.prepare_action(action)

if __name__=='__main__':unittest.main(verbosity=2)
