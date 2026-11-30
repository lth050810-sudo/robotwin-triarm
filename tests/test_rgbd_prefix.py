"""Sensor-only prefix contract: synthetic calibrated scenes, no simulator GT."""
import unittest
import numpy as np
from scripts.rgbd_prefix import Frame, locate_blocks, Prefix, PrefixError, handoff_ready, viewing_payload, camera_centered_payload, validate_refinement


def public():
    return dict(ee=[[0.,0.,1.,1.,0.,0.,0.]]*3,
                control_target=[0.,0.,0.,0.,0.,0.,0.,1.]*3,
                state=[0.,0.,0.,0.,0.,0.,0.,1.]*3,
                contact=dict(states={f'arm_{i}':'FREE' for i in range(3)},
                             gripper_targets={f'arm_{i}':1. for i in range(3)},
                             pending=None,release_adjustment=None),previous_result=None)


class VisionTest(unittest.TestCase):
    def frame(self):
        # Downward CV camera at z=1.1; three 50 mm top faces at z=.8.
        n=600; rgb=np.zeros((n,n,3),np.uint8);depth=np.zeros((n,n))
        for x,color in [(100,(0,0,220)),(300,(220,0,0)),(500,(0,220,0))]:
            rgb[250:350,x-50:x+50]=color;depth[250:350,x-50:x+50]=.3
        k=np.array([[600.,0.,300.],[0.,600.,300.],[0.,0.,1.]])
        e=np.array([[1.,0.,0.,0.],[0.,-1.,0.,0.],[0.,0.,-1.,1.1]])
        return Frame(rgb,depth,k,e)

    def test_pixel_centers_and_cv_extrinsics_recover_metric_centers(self):
        centers,audit=locate_blocks([self.frame()])
        np.testing.assert_allclose(centers,[[-.1,0.,.775],[0.,0.,.775],[.1,0.,.775]],atol=.0003)
        self.assertEqual(len(audit),3)

    def test_missing_color_is_failure_not_a_nominal_position_fallback(self):
        f=self.frame();f.rgb[:,:,1]=0
        with self.assertRaises(PrefixError):locate_blocks([f])

    def test_nonfinite_calibration_is_rejected(self):
        f=self.frame();f.extrinsic[0,0]=np.nan
        with self.assertRaises(PrefixError):locate_blocks([f])

    def test_two_equal_blue_candidates_are_not_silently_disambiguated(self):
        f=self.frame();f.rgb[50:150,50:150]=[0,0,220];f.depth[50:150,50:150]=.3
        with self.assertRaises(PrefixError):locate_blocks([f])

    def test_colored_table_reflection_does_not_expand_cube_top(self):
        f=self.frame();f.rgb[350:390,450:550]=[0,220,0];f.depth[350:390,450:550]=.35
        centers,_=locate_blocks([f])
        np.testing.assert_allclose(centers[2],[.1,0.,.775],atol=.0003)

    def test_partial_top_may_support_coarse_view_but_not_precise_closure(self):
        f=self.frame();f.rgb[250:350,540:550]=0
        locate_blocks([f])
        with self.assertRaises(PrefixError):locate_blocks([f],max_uncertainty_m=.0004)


class ControllerTest(unittest.TestCase):
    def test_alignment_wait_holds_applied_joints_instead_of_replanning_ik(self):
        c=Prefix(np.array([[-.2,.1,.775],[.2,.1,.775],[0.,.02,.775]]),.14577)
        c.phase='align';o=public()
        o['control_target']=[.1,.2,.3,-1.,.4,1.,.5,.7]*3
        p=c.next(o)
        self.assertEqual(p['action_type'],'qpos')
        np.testing.assert_equal(np.array(p['action']).reshape(3,8)[:,:7],[[.1,.2,.3,-1.,.4,1.,.5]]*3)
        np.testing.assert_equal(np.array(p['action']).reshape(3,8)[:,7],[1.]*3)

    def test_alignment_correction_uses_only_measured_ee_residual(self):
        centers=np.array([[-.2,.1,.775],[.2,.1,.775],[0.,.02,.775]])
        c=Prefix(centers,.14577);c.phase='align';c.corrections=1;o=public()
        poses=np.column_stack((centers+np.array([0.,0.,.14577]),np.tile([1.,0.,0.,0.],(3,1))))
        poses[2,0]=-.0005;o['ee']=poses.tolist()
        p=c.next(o)
        self.assertEqual(p['action_type'],'ee')
        self.assertAlmostEqual(np.asarray(p['action']).reshape(3,8)[2,0],.00025)

    def test_camera_centering_uses_calibrated_camera_to_robot_displacement(self):
        o=public();e=np.array([[1.,0.,0.,0.],[0.,-1.,0.,0.],[0.,0.,-1.,1.1]])
        p=camera_centered_payload(o,e,[-.2,.1,.775],0)
        # Camera goes from (0,0,1.1) to (-.2,.1,.955); robot follows the same delta.
        np.testing.assert_allclose(np.asarray(p['action']).reshape(3,8)[0,:3],[-.2,.1,.855])

    def test_visual_refinement_rejects_discordant_measurements(self):
        centers=np.array([[-.2,.1,.775],[.2,.1,.775],[0.,.02,.775]])
        np.testing.assert_equal(validate_refinement(centers,centers+.0001),centers+.0001)
        with self.assertRaises(PrefixError):validate_refinement(centers,centers+.02)
    def test_viewing_motion_is_relative_to_measured_robot_not_block_positions(self):
        o=public();o['ee']=[[-.25,.02,.95,1.,0.,0.,0.],[.26,.03,.94,1.,0.,0.,0.],[0.,.2,1.,1.,0.,0.,0.]]
        p=viewing_payload(o,0)
        a=np.asarray(p['action']).reshape(3,8)
        np.testing.assert_allclose(a[0,:3],[-.35,.02,1.05])
        np.testing.assert_equal(a[1,:7],o['ee'][1])
        self.assertEqual(p['holding'],[])

    def test_refused_move_stops_without_gt_driven_retry(self):
        c=Prefix(np.array([[-.2,.1,.775],[.2,.1,.775],[0.,.02,.775]]),.14577)
        o=public();o['previous_result']=dict(accepted=False,safety_abort=False)
        with self.assertRaises(PrefixError):c.next(o)

    def test_pending_or_release_adjustment_cannot_pass_gate(self):
        o=public();o['contact']['states']={f'arm_{i}':'HELD' for i in range(3)}
        self.assertTrue(handoff_ready(o))
        o['contact']['pending']={'kind':'close'};self.assertFalse(handoff_ready(o))
        o['contact']['pending']=None;o['contact']['release_adjustment']={};self.assertFalse(handoff_ready(o))

    def test_move_preserves_applied_grip_not_a_historic_constant(self):
        c=Prefix(np.array([[-.2,.1,.775],[.2,.1,.775],[0.,.02,.775]]),.14577)
        o=public();o['contact']['gripper_targets']=dict(arm_0=.51,arm_1=.58,arm_2=.62)
        p=c.next(o)
        np.testing.assert_equal(np.array(p['action']).reshape(3,8)[:,7],[.51,.58,.62])

    def test_unknown_contact_state_is_not_treated_as_free(self):
        c=Prefix(np.zeros((3,3)),.14577);o=public();o['contact']['states']['arm_2']='FAULT'
        with self.assertRaises(PrefixError):c.next(o)

    def test_three_closure_chunks_precede_lift_and_secure_hold(self):
        from pathlib import Path
        from scipy.spatial.transform import Rotation
        from scripts.rgbd_prefix_kinematics import PandaKinematics
        bases=[[-.65,0.,.75,1.,0.,0.,0.],[.65,0.,.75,0.,0.,0.,1.],[0.,.65,.75,2**-.5,0.,0.,-2**-.5]]
        m=PandaKinematics((Path(__file__).resolve().parents[1]/'assets/embodiments/franka-panda/panda.urdf').read_text(),bases)
        q=np.array([0.,.19634954,0.,-2.61799388,0.,2.94159265,.78539816])
        transforms=[m.forward(q,i) for i in range(3)]
        poses=[]
        for t in transforms:
            xyzw=Rotation.from_matrix(t[:3,:3]).as_quat();poses.append(np.r_[t[:3,3],xyzw[[3,0,1,2]]])
        centers=np.array(poses)[:,:3]-[0.,0.,.14577]
        c=Prefix(centers,.14577,kinematics=m);c.phase='align';o=public();o['ee']=np.array(poses).tolist()
        o['state']=o['control_target']=np.tile(np.r_[q,1.],3).tolist()
        self.assertEqual(c.next(o)['requests'][0]['op'],'begin_close')
        o['contact']['pending']=dict(kind='close',cursor=100,budget=300,arms=['arm_0','arm_1','arm_2'])
        o['contact']['states']={f'arm_{i}':'CLOSING' for i in range(3)}
        self.assertEqual(c.next(o)['requests'][0]['op'],'continue_close')
        o['contact']['pending']['cursor']=200
        self.assertEqual(c.next(o)['requests'][0]['op'],'continue_close')
        o['contact']['pending']=None;o['contact']['states']={f'arm_{i}':'HELD' for i in range(3)}
        lift=c.next(o)
        self.assertEqual(lift['action_type'],'qpos')
        joints=np.asarray(lift['action']).reshape(3,8)[:,:7]
        for i in range(3):np.testing.assert_allclose(m.forward(joints[i],i)[:3,3]-transforms[i][:3,3],[0.,0.,.005],atol=2e-6,rtol=0)
        self.assertEqual([x['arm'] for x in lift['holding']],['arm_0','arm_1','arm_2'])
        self.assertEqual(c.next(o)['requests'][0]['op'],'hold')

    def test_held_motion_without_robot_calibration_fails_closed(self):
        c=Prefix(np.zeros((3,3)),.14577);c.phase='closing';c.close_chunks=3
        o=public();o['contact']['states']={f'arm_{i}':'HELD' for i in range(3)}
        with self.assertRaises(PrefixError):c.next(o)

    def test_handoff_does_not_ignore_companion_arm_tracking_error(self):
        c=Prefix(np.zeros((3,3)),.14577);o=public()
        c.phase='stage_blue';c.target=np.array([[-.01145,-.06201,.99015],[.24,.1,.99283],[.01106,.2151,1.00591]])
        o['ee']=np.column_stack((c.target,np.tile([1.,0.,0.,0.],(3,1)))).tolist()
        o['ee'][1][0]+=.01
        o['contact']['states']={f'arm_{i}':'HELD' for i in range(3)}
        with self.assertRaises(PrefixError):c.next(o)

if __name__=='__main__':unittest.main()
