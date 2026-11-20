import importlib.util
import os
import ast
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np
ROOT=Path('/root/robotwin-triarm/RoboTwin-src');HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'tests'),str(HERE)]
from test_triarm_execution import robot_fixture
if (HERE/'triarm_contact_contract.py').exists():
    from triarm_contact_contract import ContactBook
else:
    from envs.robot.triarm_contact_contract import ContactBook
from envs.robot import triarm_execution as original


class ExecutorContactTests(unittest.TestCase):
    def setUp(self):
        self.ex=original
        if os.getenv('CANDIDATE_EXECUTOR'):
            spec=importlib.util.spec_from_file_location('envs.robot.contact_execution_candidate',HERE/'triarm_execution_candidate.py')
            self.ex=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.ex)
        self.robot=robot_fixture();self.robot.stop_motion=lambda:None
        self.scene=object();self.actor=object();self.book=ContactBook(self.scene,0,'test',[(self.actor,'arm_0')])
        token=self.book.issue(self.actor,'arm_0',scene=self.scene,episode=0)
        self.book.begin(token,actor=self.actor,arm='arm_0',scene=self.scene,episode=0,step=0)
        for s in range(1,21):self.book.observe(self.actor,step=s,dt=.004,bilateral=True,separated=False,stable=True)
        self.task=SimpleNamespace(robot=self.robot,_triarm_contact=SimpleNamespace(fault=self.book.fault),safety_abort=False)
        self.guard=self.ex.ExecutionGuard(self.task)
        self.control={'left_gripper':dict(result=[.4],num_step=1,per_step=0.)}
    def test_held_contact_cannot_excuse_wrong_written_drive(self):
        compiled=self.ex.compile_controls(self.robot,self.control)
        self.assertFalse(self.guard.verify_drives(compiled,0))
        self.assertEqual(self.task.last_action_result['reason'],'COMMAND_MISMATCH')
        self.assertEqual(self.book.record(self.actor).state,'FAULT')
    def test_correct_written_target_can_differ_from_measured_finger_position(self):
        compiled=self.ex.compile_controls(self.robot,self.control)
        for tag,value,eps in compiled['frames'][0]['grippers']:self.robot.set_gripper(value,tag,eps)
        self.assertNotEqual(float(self.robot.left_entity.q[2]),float(self.robot.left_entity.joints[2].get_drive_target()[0]))
        self.assertTrue(self.guard.verify_drives(compiled,0))
        self.assertEqual(self.book.record(self.actor).state,'HELD')
    def test_abort_latches_record_and_does_not_open_gripper(self):
        before=self.robot.left_entity.joints[2].get_drive_target().copy()
        self.guard.abort('after_step',dict(accepted=False,reason='CONTACT_OVERLOAD'))
        self.assertTrue(self.task.safety_abort)
        self.assertEqual(self.book.record(self.actor).state,'FAULT')
        np.testing.assert_equal(self.robot.left_entity.joints[2].get_drive_target(),before)
        np.testing.assert_equal(self.robot.left_entity.joints[2].get_drive_velocity_target(),[0.])
    def test_without_controller_compilation_and_feedback_are_unchanged(self):
        old=original.compile_controls(self.robot,self.control);new=self.ex.compile_controls(self.robot,self.control)
        np.testing.assert_equal(new['drive_targets'],old['drive_targets'])
        np.testing.assert_equal(new['path'],old['path'])
        del self.task._triarm_contact
        self.assertFalse(self.guard.verify_drives(new,0))
        self.assertEqual(self.task.last_action_result['reason'],'COMMAND_MISMATCH')
    def test_safety_fault_cannot_be_overridden_by_task_success(self):
        path=HERE/'sort_woodenblocks_candidate.py' if os.getenv('CANDIDATE_EXECUTOR') else ROOT/'envs/sort_woodenblocks_triarm.py'
        tree=ast.parse(path.read_text(encoding='utf-8'))
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='sort_woodenblocks_triarm')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='check_success')
        namespace={};exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),'exec'),namespace)
        state=SimpleNamespace(_sort_ready=True,_sort_success=True,safety_abort=False)
        self.assertTrue(namespace['check_success'](state))
        state.safety_abort=True;self.assertFalse(namespace['check_success'](state))
    def test_rejected_held_motion_latches_contact_fault(self):
        self.task._triarm_contact.active_entries=lambda:[self.book.record(self.actor)]
        guard=self.ex.ExecutionGuard(self.task,current_query=lambda _:dict(accepted=True),
                                     preflight_query=lambda *_:(None,dict(accepted=False,reason='COLLISION')))
        self.assertIsNone(guard.prepare(self.control))
        self.assertTrue(self.task.safety_abort)
        self.assertEqual(self.book.record(self.actor).state,'FAULT')
    def test_noncontact_preflight_rejection_keeps_legacy_feedback(self):
        del self.task._triarm_contact
        guard=self.ex.ExecutionGuard(self.task,current_query=lambda _:dict(accepted=True),
                                     preflight_query=lambda *_:(None,dict(accepted=False,reason='COLLISION')))
        self.assertIsNone(guard.prepare(self.control));self.assertFalse(self.task.safety_abort)
    def test_nested_abort_preserves_first_failure_details(self):
        self.guard.abort('after_step',dict(accepted=False,reason='WORLD_UNVERIFIED',detail='Actual contact evidence missing'))
        self.guard.abort('contact_contract',dict(accepted=False,reason='CONTACT_CONTRACT',detail='Outer action failed'))
        self.assertEqual(self.task.last_action_result['stage'],'after_step')
        self.assertEqual(self.task.last_action_result['detail'],'Actual contact evidence missing')
        self.assertEqual(self.task.last_action_result['reason'],'WORLD_UNVERIFIED')
        self.assertEqual(self.task.last_action_result['contexts'][-1]['detail'],'Outer action failed')


if __name__=='__main__':unittest.main(verbosity=2)
