"""Local setdown path bounds, native FK evidence and failure behavior."""
import importlib.util,os,sys,unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import sapien
import transforms3d as t3d
ROOT=Path('/root/robotwin-triarm/RoboTwin-src')
p=Path(os.getenv('MOTION_CANDIDATE',ROOT/'envs/robot/triarm_contact_motion.py'))
spec=importlib.util.spec_from_file_location('setdown_under_test',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class LocalMotionTests(unittest.TestCase):
    def setUp(self):
        self.q=np.array([0.,0.,1.,0.,0.,0.,.02,.02]);self.live=self.q.copy();self.mode='normal';self.calls=0
        self.link=NS(get_name=lambda:'link6',pose=sapien.Pose([0,0,1]))
        self.model_q=self.q.copy()
        def forward(q):self.model_q=np.asarray(q).copy()
        def pose(i):
            xyz=self.model_q[:3].copy()
            if self.mode=='fk_bad' and self.calls:xyz[0]+=.001
            if self.mode=='initial_fk_bad':xyz[0]+=.001
            return sapien.Pose(xyz,t3d.euler.euler2quat(*self.model_q[3:6]))
        def inverse(index,target,q,mask,**kw):
            self.calls+=1;r=np.asarray(q).copy();r[:3]=target.p;r[3:6]=t3d.euler.quat2euler(target.q)
            if self.mode=='ik_fail':return r,False,np.zeros(6)
            if self.mode=='nan':r[0]=np.nan
            if self.mode=='inactive':r[7]+=.001
            if self.mode=='branch':r[3]+=1.
            if self.mode=='scene_step':self.task._sim_step+=1
            return r,True,np.zeros(6)
        self.model=NS(compute_forward_kinematics=forward,get_link_pose=pose,compute_inverse_kinematics=inverse)
        self.limits=np.array([[-2,2]]*6+[[0,.04]]*2,dtype=float)
        joints=[NS(get_name=lambda i=i:'joint'+str(i)) for i in range(1,9)]
        self.art=NS(get_qpos=lambda:self.live.copy(),get_qlimits=lambda:self.limits.copy(),create_pinocchio_model=lambda:self.model,
                    get_links=lambda:[NS(pose=sapien.Pose(),get_name=lambda:'base'),self.link],get_active_joints=lambda:joints)
        self.task=NS(_sim_step=100,scene=NS(get_timestep=lambda:.004),get_arm_pose=lambda arm:[0,0,1,1,0,0,0],robot=NS(third_arm_joints=joints[:6]))
        self.entry=dict(index=2,side='third',record=NS(state='HELD'),support=NS(kind='placement'),art=self.art,anchor=NS(entity=self.link))
        self.target=[0,0,.9995,1,0,0,0]
    def run_plan(self,feedback=True):return module.plan_setdown(self.task,self.entry,self.target,feedback=feedback,reference=[0,0,1,1,0,0,0] if feedback else None,descent=.0005 if feedback else None)
    def test_micro_path_is_monotone_bounded_and_stops_at_both_ends(self):
        result=self.run_plan();p=result['position'];v=result['velocity']
        self.assertEqual(p.shape,(151,6));self.assertEqual(v.shape,p.shape)
        np.testing.assert_array_equal(p[0],self.q[:6]);np.testing.assert_allclose(p[-1,:3],self.target[:3],atol=2e-7)
        self.assertTrue(np.all(np.diff(p[:,2])<=1e-9));self.assertLess(np.max(abs(p[:,:2])),1e-9)
        np.testing.assert_array_equal(v[[0,-1]],np.zeros((2,6)));np.testing.assert_array_equal(self.live,self.q)
        self.assertEqual(self.task._sim_step,100)
    def test_feedback_holds_endpoint_without_additional_displacement(self):
        result=self.run_plan();positions=result['position'];velocities=result['velocity']
        self.assertEqual(len(positions),151)
        np.testing.assert_allclose(positions[50:],np.broadcast_to(positions[50],(101,6)),atol=1e-7,rtol=0)
        np.testing.assert_array_equal(velocities[50:],np.zeros((101,6)))
        self.assertLessEqual(8*len(positions)*.004,6.)
        self.assertLessEqual(len(positions),250)
    def test_final_descent_uses_bounded_straight_translation(self):
        self.target[:3]=[.002,-.001,.92];result=self.run_plan(feedback=False)
        self.assertEqual(result['position'].shape,(251,6));np.testing.assert_allclose(result['position'][-1,:3],self.target[:3],atol=2e-7)
    def test_wrong_arm_or_unheld_or_wrong_support_rejected(self):
        for field,value in [('index',1),('record',NS(state='FREE')),('support',NS(kind='pickup'))]:
            old=self.entry[field];self.entry[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):self.run_plan()
            self.entry[field]=old
    def test_invalid_target_rejected_before_ik(self):
        for target in ([0]*6,[0,0,float('nan'),1,0,0,0],[0,0,.999,0,0,0,0],[0,0,.999,0,1,0,0]):
            self.target=target
            with self.subTest(target=target),self.assertRaises(ValueError):self.run_plan()
        self.assertEqual(self.calls,0)
    def test_feedback_target_must_match_the_fixed_cumulative_command(self):
        for point in ([0,0,1.0001],[.0001,0,.9995],[0,0,.9994],[0,0,1.]):
            self.target[:3]=point
            with self.subTest(point=point),self.assertRaises(ValueError):self.run_plan()
        self.assertEqual(self.calls,0)
    def test_final_descent_horizontal_and_vertical_envelope(self):
        for point in ([.006,0,.95],[0,0,.90],[0,0,1.01]):
            self.target[:3]=point
            with self.subTest(point=point),self.assertRaises(ValueError):self.run_plan(feedback=False)
    def test_small_tracking_rotation_is_corrected_to_fixed_reference(self):
        self.live[3]=.002;self.link.pose=sapien.Pose([0,0,1],t3d.euler.euler2quat(.002,0,0))
        self.task.get_arm_pose=lambda arm:[0,0,1,*t3d.euler.euler2quat(.002,0,0)]
        result=self.run_plan();self.assertAlmostEqual(result['position'][-1,3],0.,places=6)
        self.assertLessEqual(np.max(abs(result['position'][:,3])),.0020001)
    def test_feedback_rotation_correction_is_bounded(self):
        self.task.get_arm_pose=lambda arm:[0,0,1,*t3d.euler.euler2quat(.02,0,0)]
        with self.assertRaises(ValueError):self.run_plan()
    def test_feedback_total_budget_cannot_be_extended(self):
        with self.assertRaises(ValueError):
            module.plan_setdown(self.task,self.entry,[0,0,.996,1,0,0,0],feedback=True,
                                reference=[0,0,1,1,0,0,0],descent=.004)
    def test_feedback_cannot_omit_reference_authority(self):
        with self.assertRaises(ValueError):module.plan_setdown(self.task,self.entry,self.target,feedback=True)
    def test_timestep_must_match_calibration(self):
        self.task.scene.get_timestep=lambda:.008
        with self.assertRaises(ValueError):self.run_plan()
    def test_ik_failure_is_not_retried_with_a_global_path(self):
        self.mode='ik_fail'
        with self.assertRaises(ValueError):self.run_plan()
        self.assertEqual(self.calls,1)
    def test_nonfinite_inactive_or_branch_changed_ik_rejected(self):
        for mode in ('nan','inactive','branch'):
            self.mode=mode
            with self.subTest(mode=mode),self.assertRaises(ValueError):self.run_plan()
    def test_joint_limits_are_checked_on_local_solution(self):
        self.limits[2,0]=.9998
        with self.assertRaises(ValueError):self.run_plan()
    def test_fk_must_match_initial_native_scene_and_each_waypoint(self):
        for mode in ('initial_fk_bad','fk_bad'):
            self.calls=0;self.mode=mode
            with self.subTest(mode=mode),self.assertRaises(ValueError):self.run_plan()
    def test_saved_local_path_replays_with_fk_validation(self):
        plan=self.run_plan();calls=self.calls
        replay=module.plan_setdown(self.task,self.entry,self.target,feedback=True,reference=[0,0,1,1,0,0,0],descent=.0005,recorded_plan=plan)
        np.testing.assert_array_equal(replay['position'],plan['position']);self.assertEqual(self.calls,calls)
    def test_saved_path_cannot_hide_an_intermediate_excursion(self):
        plan=self.run_plan();plan['position'][25,0]=.004
        with self.assertRaises(ValueError):
            module.plan_setdown(self.task,self.entry,self.target,feedback=True,reference=[0,0,1,1,0,0,0],descent=.0005,recorded_plan=plan)
    def test_saved_path_cannot_change_feedforward_velocity(self):
        plan=self.run_plan();plan['velocity'][20,0]=1.
        with self.assertRaises(ValueError):
            module.plan_setdown(self.task,self.entry,self.target,feedback=True,reference=[0,0,1,1,0,0,0],descent=.0005,recorded_plan=plan)
    def test_float32_rotation_rounding_is_not_physical_rotation(self):
        rotation=t3d.euler.euler2mat(.002,.003,.004).astype(np.float32).astype(float)
        self.assertLess(module._rotation_error(rotation,rotation),1e-10)
        rotated=rotation@t3d.euler.euler2mat(.001,0,0)
        self.assertAlmostEqual(module._rotation_error(rotation,rotated),.001,places=7)
    def test_saved_path_rejects_extra_execution_keys(self):
        plan=self.run_plan();plan['update_mask']=np.zeros_like(plan['position'],dtype=bool)
        with self.assertRaises(ValueError):
            module.plan_setdown(self.task,self.entry,self.target,feedback=True,reference=[0,0,1,1,0,0,0],descent=.0005,recorded_plan=plan)
    def test_planning_must_not_advance_physics(self):
        self.mode='scene_step'
        with self.assertRaises(ValueError):self.run_plan()

if __name__=='__main__':unittest.main(verbosity=2)
