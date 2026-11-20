"""Execution contracts using real robot setters with scalar-joint test doubles."""
import copy
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs.robot.triarm_robot import TriArmRobot
from envs.robot.triarm_execution import compile_controls, hold_measured, ExecutionGuard


class Joint:
    def __init__(self, name, target=0.):
        self.name = name; self.drive_target = np.array([target], dtype=np.float32)
        self.velocity = np.array([.2], dtype=np.float32)
    def get_name(self): return self.name
    def get_drive_target(self): return self.drive_target.copy()
    def get_drive_velocity_target(self): return self.velocity.copy()
    def set_drive_target(self, v): self.drive_target[:] = v
    def set_drive_velocity_target(self, v): self.velocity[:] = v
    def get_limits(self): return np.array([[-2., 2.]], dtype=np.float32)


class Body:
    def __init__(self, prefix):
        self.joints = [Joint(prefix+n) for n in ('a', 'b', 'g', 'm')]
        self.q = np.array([.1, -.1, .04, -.03], dtype=np.float32)
    def get_active_joints(self): return self.joints
    def get_qpos(self): return self.q.copy()


def robot_fixture():
    robot = object.__new__(TriArmRobot); robot._entity_qf = lambda entity: None
    for side in ('left', 'right', 'third'):
        body = Body(side)
        setattr(robot, side+'_entity', body)
        setattr(robot, side+'_arm_joints', body.joints[:2])
        setattr(robot, side+'_gripper', [(body.joints[2], 1., 0.), (body.joints[3], -1., .01)])
        setattr(robot, side+'_gripper_scale', [-.01, .04])
        body.joints[2].set_drive_target(.04); body.joints[3].set_drive_target(-.03)
    return robot


def drives(robot):
    return np.concatenate([np.array([j.get_drive_target()[0] for j in getattr(robot, s+'_entity').joints]) for s in ('left','right','third')])


class CompilationTest(unittest.TestCase):
    def test_matches_real_setters_signed_epsilon_mimic_and_shorter_hold(self):
        r = robot_fixture(); before = drives(r).copy()
        control = {
            'left_arm': dict(position=np.array([[.2,.3]]), velocity=np.array([[.1,.2]])),
            'third_arm': dict(position=np.array([[.2,.1],[.3,.2],[.4,.3]]), velocity=np.ones((3,2))*.1),
            'left_gripper': dict(result=[.2,.2,.2], num_step=3, per_step=-.1),
            'right_gripper': dict(result=[1.,1.], num_step=2, per_step=.1),
            'third_gripper': dict(result=[.4,.4,.4], num_step=3, per_step=-.2),
        }
        compiled = compile_controls(r, control)
        np.testing.assert_array_equal(drives(r), before)
        np.testing.assert_array_equal(compiled['path'][0], np.tile([np.float32(.1),np.float32(-.1),np.float32(.04),np.float32(-.03)],3))
        for i, frame in enumerate(compiled['frames']):
            for tag, pos, vel in frame['arms']: r.set_arm_joints(pos, vel, tag)
            for tag, value, eps in frame['grippers']: r.set_gripper(value, tag, eps)
            np.testing.assert_array_equal(drives(r), compiled['drive_targets'][i])
        self.assertEqual(len(compiled['frames']), 3)
        np.testing.assert_array_equal(r.left_entity.joints[0].velocity, [0.])
        self.assertAlmostEqual(float(r.third_entity.joints[2].drive_target[0]), .01, places=6)

    def test_freezes_commands_against_source_mutation(self):
        r=robot_fixture(); p=np.array([[.2,.3]])
        result=compile_controls(r, {'left_arm':dict(position=p,velocity=np.zeros_like(p))})
        p[:]=9.
        np.testing.assert_array_equal(result['frames'][0]['arms'][0][1], [.2,.3])
        self.assertFalse(result['path'].flags.writeable)

    def test_malformed_later_stream_never_writes_drives(self):
        r=robot_fixture(); before=drives(r)
        with self.assertRaises(ValueError):
            compile_controls(r, {'left_gripper':dict(result=[.1],num_step=1,per_step=0),
                                 'third_arm':dict(position=[[1.,2.]],velocity=[[float('nan'),0.]])})
        np.testing.assert_array_equal(drives(r),before)

    def test_shared_articulation_is_deduplicated(self):
        r=robot_fixture(); r.right_entity=r.left_entity
        r.right_arm_joints=[]; r.right_gripper=[]
        result=compile_controls(r,{})
        self.assertEqual(result['path'].shape, (2,8))

    def test_applied_target_is_used_when_measured_grip_is_blocked(self):
        r=robot_fixture(); r.third_entity.q[2]=.035
        r.third_entity.joints[2].set_drive_target(.005)
        r.third_entity.joints[3].set_drive_target(.005)
        compiled=compile_controls(r, {'third_gripper':dict(result=[0.],num_step=1,per_step=-.1)})
        r.set_gripper(0., 'arm_2', -.1)
        np.testing.assert_array_equal(drives(r), compiled['drive_targets'][0])
        self.assertAlmostEqual(float(compiled['drive_targets'][0][-2]), 0.,places=6)


class EmergencyHoldTest(unittest.TestCase):
    def test_holds_measured_arm_and_preserves_grip_preload(self):
        r=robot_fixture(); before=drives(r)
        hold_measured(r)
        for n,s in enumerate(('left','right','third')):
            body=getattr(r,s+'_entity')
            np.testing.assert_array_equal([j.get_drive_target()[0] for j in body.joints[:2]],body.q[:2])
            np.testing.assert_array_equal([j.get_drive_target()[0] for j in body.joints[2:]],before[n*4+2:n*4+4])
            self.assertTrue(all(j.get_drive_velocity_target()[0]==0 for j in body.joints))

    def test_invalid_feedback_does_not_partially_write(self):
        r=robot_fixture(); r.third_entity.q[0]=np.nan; before=drives(r)
        with self.assertRaises(ValueError): hold_measured(r)
        np.testing.assert_array_equal(drives(r),before)


class GuardTest(unittest.TestCase):
    def task(self):
        from types import SimpleNamespace
        return SimpleNamespace(robot=robot_fixture(),eval_success=False,safety_abort=False,_sim_step=12)
    def test_warning_allows_step_and_is_reported(self):
        task=self.task(); warning=dict(accepted=True,reason='OK',warnings=[['a','b']])
        guard=ExecutionGuard(task,current_query=lambda task:warning)
        self.assertTrue(guard.check('before_step'))
        self.assertEqual(task.last_collision_check['warnings'],[['a','b']])
        self.assertFalse(task.safety_abort)
    def test_runtime_collision_latches_abort_and_overrides_success(self):
        task=self.task(); task.eval_success=True; task.plan_success=True
        guard=ExecutionGuard(task,current_query=lambda task:dict(accepted=False,reason='COLLISION',collision=['a','b']))
        self.assertFalse(guard.check('after_step'))
        self.assertTrue(task.safety_abort); self.assertFalse(task.eval_success)
        self.assertFalse(task.plan_success)
        self.assertFalse(task.last_action_result['success'])
        self.assertEqual(task.last_action_result['stage'],'after_step')
        guard.current_query=lambda task:dict(accepted=True)
        self.assertFalse(guard.check('before_step'))
    def test_query_exception_stops_instead_of_bypassing(self):
        task=self.task()
        def broken(task): raise TimeoutError('delayed')
        guard=ExecutionGuard(task,current_query=broken)
        self.assertFalse(guard.check('before_step'))
        self.assertTrue(task.safety_abort)
        self.assertEqual(task.last_action_result['reason'],'WORLD_UNVERIFIED')
    def test_rejected_candidate_does_not_write_or_latch_runtime_abort(self):
        task=self.task(); before=drives(task.robot)
        guard=ExecutionGuard(task,current_query=lambda t:dict(accepted=True),
            preflight_query=lambda t,s: (None,dict(accepted=False,reason='COLLISION')))
        self.assertIsNone(guard.prepare({}))
        self.assertFalse(task.safety_abort)
        np.testing.assert_array_equal(drives(task.robot),before)
    def test_bad_feedback_still_clears_feedforward_velocity_on_abort(self):
        task=self.task();task.robot.third_entity.q[0]=np.nan
        guard=ExecutionGuard(task,current_query=lambda t:dict(accepted=False,reason='COLLISION'))
        self.assertFalse(guard.check('before_step'))
        self.assertIn('hold_error',task.last_action_result)
        for side in ('left','right','third'):
            self.assertTrue(all(j.get_drive_velocity_target()[0]==0 for j in getattr(task.robot,side+'_entity').joints))


class ExecutorHookTest(unittest.TestCase):
    def test_policy_preflight_rejection_has_no_writes_or_physics(self):
        from test_triarm_policy_control import make_task,qpos_action
        from types import SimpleNamespace
        task=make_task(); task._execution_guard=SimpleNamespace(prepare=lambda c:None)
        self.assertFalse(task.take_action(qpos_action()))
        self.assertEqual(task.robot.commands,[]); self.assertEqual(task.robot.grippers,[])
        self.assertEqual(task.scene.samples,[])
    def test_expert_preflight_rejection_does_not_write_gripper(self):
        from test_triarm_policy_control import make_task
        from types import SimpleNamespace
        task=make_task(); task.save_freq=None
        task._execution_guard=SimpleNamespace(prepare=lambda c:None)
        self.assertFalse(task.take_dense_action({'third_gripper':dict(num_step=1,result=[.5],per_step=0.)}))
        self.assertEqual(task.robot.grippers,[]); self.assertEqual(task.scene.samples,[])
    def test_pre_step_rejection_prevents_physics(self):
        from test_triarm_policy_control import make_task
        from types import SimpleNamespace
        from envs.robot.triarm_execution import ExecutionStopped
        task=make_task(); task._execution_guard=SimpleNamespace(check=lambda stage:False)
        with self.assertRaises(ExecutionStopped): task._step_scene()
        self.assertEqual(task.scene.samples,[])
    def test_post_step_rejection_counts_completed_step_only(self):
        from test_triarm_policy_control import make_task
        from types import SimpleNamespace
        from envs.robot.triarm_execution import ExecutionStopped
        task=make_task(); stages=[]
        def check(stage): stages.append(stage); return stage=='before_step'
        task._execution_guard=SimpleNamespace(check=check)
        with self.assertRaises(ExecutionStopped): task._step_scene()
        self.assertEqual(stages,['before_step','after_step']); self.assertEqual(task._sim_step,1)
        self.assertEqual(len(task.scene.samples),1)
    def test_dual_physics_does_not_use_triarm_guard(self):
        from test_triarm_policy_control import make_task
        from types import SimpleNamespace
        task=make_task('dual_arm'); task._execution_guard=SimpleNamespace(check=lambda stage:False)
        task._step_scene(); self.assertEqual(len(task.scene.samples),1)
    def test_open_wrapper_propagates_execution_rejection(self):
        from test_triarm_policy_control import make_task
        task=make_task()
        task.set_gripper=lambda **kw: ({},{})
        task.take_dense_action=lambda *a,**kw:False
        self.assertIs(task.together_open_gripper(save_freq=None),False)


if __name__=='__main__': unittest.main()
