"""Public legacy entry uses real compiler/setters; geometry alone is stubbed."""
import copy
import unittest
from types import SimpleNamespace
import numpy as np
from envs._base_task import Base_Task
from envs.robot.triarm_execution import ExecutionGuard,compile_controls
from test_triarm_execution import robot_fixture,drives


def plan(n, start):
    return dict(status='Success',position=np.repeat((start+np.arange(n)*.1)[:,None],2,axis=1),velocity=np.ones((n,2))*.2)


def task_fixture(nleft=2,nright=3,mode='tri_arm',replay=False,reject=False):
    t=object.__new__(Base_Task);t.robot=robot_fixture();t.robot_mode=mode
    t.plan_success=True;t.need_plan=not replay;t.save_freq=None;t.render_freq=0
    t.eval_success=False;t.safety_abort=False;t._sim_step=0;t._sim_time=0.;t._update_render=lambda:None
    left,right=plan(nleft,.1),plan(nright,.4)
    t.left_joint_path=[copy.deepcopy(left)] if replay else []
    t.right_joint_path=[copy.deepcopy(right)] if replay else []
    t.left_cnt=t.right_cnt=0
    t.robot.left_plan_path=lambda *a,**kw: copy.deepcopy(left)
    t.robot.right_plan_path=lambda *a,**kw: copy.deepcopy(right)
    t.writes=[];t.ticks=[];t.preflights=[]
    original=t.robot.set_arm_joints
    def setter(p,v,tag):
        t.writes.append((tag,np.array(p),np.array(v)));original(p,v,tag)
    t.robot.set_arm_joints=setter
    last=[0]
    def step():
        t.ticks.append([(tag,float(p[0]),float(v[0])) for tag,p,v in t.writes[last[0]:]])
        last[0]=len(t.writes)
    t.scene=SimpleNamespace(step=step,get_timestep=lambda:.004)
    def preflight(task,seq):
        t.preflights.append(copy.deepcopy(seq))
        if reject:return None,dict(accepted=False,reason='COLLISION')
        return compile_controls(task.robot,seq),dict(accepted=True,reason='SAMPLED_COLLISION_CHECK_PASSED')
    t._execution_guard=ExecutionGuard(t,current_query=lambda task:dict(accepted=True,warnings=[]),preflight_query=preflight)
    return t


class LegacyEntryTest(unittest.TestCase):
    def run_pair(self,t):return t.together_move_to_pose([0]*7,[0]*7,save_freq=None)

    def test_two_three_schedule_and_final_velocity(self):
        t=task_fixture()
        self.assertTrue(self.run_pair(t));self.assertEqual(len(t.preflights),1)
        self.assertEqual([[a for a,_,_ in tick] for tick in t.ticks],[['left','right'],['right'],['left','right']])
        np.testing.assert_allclose([[p for _,p,_ in tick] for tick in t.ticks[:1]],[[.1,.4]])
        self.assertEqual(t.ticks[-1][0][2],0.);self.assertEqual(t.ticks[-1][1][2],0.)
        self.assertEqual(t._sim_step,3)

    def test_three_two_preserves_shorter_arm_last_update(self):
        t=task_fixture(3,2)
        self.assertTrue(self.run_pair(t))
        self.assertEqual([[a for a,_,_ in tick] for tick in t.ticks],[['left','right'],['left','right'],['left']])
        self.assertEqual(t.ticks[1][1][2],0.)
        self.assertEqual(t.ticks[2][0][2],0.)

    def test_rejection_precedes_writes_and_physics(self):
        t=task_fixture(reject=True);before=drives(t.robot)
        self.assertIs(self.run_pair(t),False)
        self.assertEqual(t.writes,[]);self.assertEqual(t.ticks,[])
        np.testing.assert_array_equal(drives(t.robot),before)
        self.assertFalse(t.plan_success);self.assertEqual(t.last_action_result['reason'],'COLLISION')

    def test_one_failed_plan_rejects_both_without_partial_execution(self):
        t=task_fixture();t.robot.right_plan_path=lambda *a,**kw:dict(status='Failure')
        self.assertIs(self.run_pair(t),False)
        self.assertEqual(t.writes,[]);self.assertEqual(t.ticks,[])
        self.assertFalse(t.plan_success)

    def test_cached_trajectories_replay_same_schedule(self):
        t=task_fixture(replay=True)
        self.assertTrue(self.run_pair(t))
        self.assertEqual((t.left_cnt,t.right_cnt),(1,1))
        self.assertEqual([[a for a,_,_ in tick] for tick in t.ticks],[['left','right'],['right'],['left','right']])

    def test_dual_keeps_original_schedule_and_return_without_guard_preflight(self):
        t=task_fixture(mode='dual_arm',reject=True)
        self.assertIsNone(self.run_pair(t));self.assertEqual(t.preflights,[])
        self.assertEqual([[a for a,_,_ in tick] for tick in t.ticks],[['left','right'],['right'],['left','right']])
        self.assertEqual(t.ticks[-1][0][2],.2)

    def test_invalid_pose_returns_false_without_planning_in_tri_mode(self):
        t=task_fixture()
        self.assertIs(t.together_move_to_pose(None,[0]*7,save_freq=None),False)
        self.assertFalse(t.plan_success);self.assertEqual(t.preflights,[])


class SparseCompilerTest(unittest.TestCase):
    def test_mask_freezes_and_last_active_update_clears_velocity(self):
        robot=robot_fixture();mask=np.array([True,True,False])
        seq=dict(left_arm=dict(position=np.array([[.2,.2],[.3,.3],[.3,.3]]),velocity=np.ones((3,2)),update_mask=mask))
        result=compile_controls(robot,seq);mask[:]=True
        self.assertEqual([len(f['arms']) for f in result['frames']],[1,1,0])
        np.testing.assert_array_equal(result['frames'][1]['arms'][0][2],[0.,0.])
        np.testing.assert_array_equal(result['drive_targets'][1],result['drive_targets'][2])

    def test_invalid_masks_fail_before_writes(self):
        for mask in ([1,0],[False,False],[True],None):
            robot=robot_fixture();before=drives(robot)
            with self.subTest(mask=mask),self.assertRaises(ValueError):
                compile_controls(robot,dict(left_arm=dict(position=np.ones((2,2)),velocity=np.zeros((2,2)),update_mask=mask)))
            np.testing.assert_array_equal(drives(robot),before)


if __name__=='__main__':unittest.main()
