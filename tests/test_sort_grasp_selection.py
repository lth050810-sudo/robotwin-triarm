"""Task-local selection tests; real pose math, no scene construction."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest
import numpy as np
import sapien
import transforms3d as t3d
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from envs.robot.robot import Robot
from envs.utils import ArmTag
candidate=Path(os.environ.get('SORT_TASK_SOURCE',str(ROOT/'envs/sort_woodenblocks_triarm.py')))
spec=importlib.util.spec_from_file_location('envs.sort_grasp_under_test',candidate)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
Task=mod.sort_woodenblocks_triarm

class TaskGraspTests(unittest.TestCase):
    def fixture(self):
        task=Task.__new__(Task)
        self.assertTrue(hasattr(task,'_sort_grasp_candidates'),'Task needs local candidate generation')
        task.plan_success=True
        robot=Robot.__new__(Robot)
        robot.left_rotate_lim=robot.right_rotate_lim=robot.third_rotate_lim=[.2,1.]
        robot.third_entity_origin_pose=sapien.Pose([0,.55,.75])
        task.robot=robot
        return task
    def test_piper_candidates_keep_standoff_tilt_and_apply_measured_centering(self):
        task=self.fixture()
        R=np.array([[0,1,0],[0,0,-1],[-1,0,0]])
        center=[0,0,.8,1,0,0,0]
        origin=[0,0,1.,*t3d.quaternions.mat2quat(R)]
        poses=task._sort_grasp_candidates(origin,center,ArmTag('arm_2'))
        for i,p in enumerate(poses):
            angle=.2+.08*i
            np.testing.assert_allclose(p[:3],[0,.22*np.sin(angle)-.0045,.8+.22*np.cos(angle)],atol=3e-7,rtol=0)
    def test_other_arm_candidates_unchanged(self):
        task=self.fixture()
        origin=[0,0,1.,.5,.5,.5,.5];center=[0,0,.8,1,0,0,0]
        for name in ('arm_0','arm_1'):
            arm=ArmTag(name)
            np.testing.assert_array_equal(task._sort_grasp_candidates(origin,center,arm),task.robot.create_target_pose_list(origin,center,arm))
    def selection_fixture(self,fail_all=False,fail_lift=False):
        task=self.fixture()
        initial=np.array([.25,.5,.75,.875],dtype=np.float32)
        entity=NS(get_qpos=lambda:initial.copy(),get_active_joints=lambda:[NS(get_name=lambda n=n:n) for n in ['a','grip','b','other']])
        task.robot.left_entity=entity;task.robot.left_arm_joints_name=['a','b']
        # Deterministic toy planner: only one pose passes; state sequencing is enforced.
        def plan(pose,constraint_pose=None,last_qpos=None):
            if fail_all or pose[0]!=2:return {'status':'Fail'}
            np.testing.assert_array_equal(last_qpos[[1,3]],initial[[1,3]])
            self.assertEqual(last_qpos.dtype,np.float32)
            if np.isclose(pose[2],1.):
                np.testing.assert_array_equal(last_qpos,initial)
                return dict(status='Success',position=np.array([[1.,2.]],dtype=np.float32))
            if np.isclose(pose[2],.92):
                np.testing.assert_array_equal(last_qpos[[0,2]],[1.,2.])
                self.assertEqual(constraint_pose,[1,1,1,0,0,0])
                return dict(status='Success',position=np.array([[3.,4.]],dtype=np.float32))
            np.testing.assert_allclose(pose[2],1.02)
            np.testing.assert_array_equal(last_qpos[[0,2]],[3.,4.])
            return {'status':'Fail'} if fail_lift else dict(status='Success',position=np.array([[5.,6.]],dtype=np.float32))
        task.robot.left_plan_path=plan
        q=t3d.quaternions.mat2quat(np.array([[0,1,0],[0,0,-1],[-1,0,0]]))
        task._sort_grasp_candidates=lambda origin,center,arm:[[float(i),0.,1.,*q] for i in range(10)]
        contact=np.eye(4)
        actor=NS(get_contact_point=lambda idx,fmt:contact if fmt=='matrix' else [0,0,0,1,0,0,0])
        return task,actor,initial
    def test_selection_chains_real_dtype_and_preserves_other_joints(self):
        task,actor,initial=self.selection_fixture()
        pre,grasp=task.choose_grasp_pose(actor,ArmTag('arm_0'),pre_dis=.08,contact_point_id=0)
        self.assertEqual(pre[0],2.)
        np.testing.assert_allclose(grasp[:3],[2.,0.,.92],atol=1e-12,rtol=0)
        self.assertTrue(task.plan_success)
    def test_lift_failure_cannot_be_reported_as_valid_grasp(self):
        task,actor,_=self.selection_fixture(fail_lift=True)
        with self.assertRaisesRegex(RuntimeError,'grasp'):
            task.choose_grasp_pose(actor,ArmTag('arm_0'),pre_dis=.08,contact_point_id=0)
        self.assertFalse(task.plan_success)
    def test_failed_preferred_pose_falls_back_to_another_candidate(self):
        task,actor,_=self.selection_fixture()
        candidates=task._sort_grasp_candidates
        def reordered(origin,center,arm):
            poses=candidates(origin,center,arm)
            poses[2],poses[4]=poses[4],poses[2]
            return poses
        task._sort_grasp_candidates=reordered
        pre,_=task.choose_grasp_pose(actor,ArmTag('arm_0'),pre_dis=.08,contact_point_id=0)
        self.assertEqual(pre[0],2.)
        self.assertEqual(task._sort_grasp_selection,[dict(arm='arm_0',contact=0,tilt=4)])
    def test_third_arm_routes_its_state_and_respects_explicit_contact(self):
        task,actor,_=self.selection_fixture()
        task.robot.third_entity=task.robot.left_entity
        task.robot.third_arm_joints_name=task.robot.left_arm_joints_name
        task.robot.third_plan_path=task.robot.left_plan_path
        def forbidden(*args,**kwargs):
            self.fail('Third-arm request must not use the left planner')
        task.robot.left_plan_path=forbidden
        get_contact=actor.get_contact_point
        queried=[]
        def contact(index,fmt):
            queried.append(index)
            self.assertEqual(index,1)
            return get_contact(index,fmt)
        actor.get_contact_point=contact
        candidates=task._sort_grasp_candidates
        def preferred(origin,center,arm):
            self.assertEqual(arm.canonical,'arm_2')
            poses=candidates(origin,center,arm)
            poses[2],poses[9]=poses[9],poses[2]
            return poses
        task._sort_grasp_candidates=preferred
        task.choose_grasp_pose(actor,ArmTag('arm_2'),pre_dis=.08,contact_point_id=1)
        self.assertTrue(queried)
        self.assertEqual(task._sort_grasp_selection,[dict(arm='arm_2',contact=1,tilt=9)])
    def test_no_candidate_fails_explicitly(self):
        task,actor,_=self.selection_fixture(fail_all=True)
        with self.assertRaisesRegex(RuntimeError,'grasp'):
            task.choose_grasp_pose(actor,ArmTag('arm_0'),pre_dis=.08,contact_point_id=0)
        self.assertFalse(task.plan_success)

if __name__=='__main__':unittest.main(verbosity=2)
