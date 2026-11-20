import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from envs._base_task import Base_Task
from envs.stack_blocks_triarm import stack_blocks_triarm
from envs.task_support.stack_blocks_triarm.factory_task import FactoryProbe

class CompletionTests(unittest.TestCase):
 def test_public_executor_honors_opt_in_completion_without_changing_legacy(self):
  for opted_in in (False,True):
   t=Base_Task.__new__(Base_Task);t._triarm_contact=None;t.render_freq=0;t.eval_video_path=None;t.eval_success=False;t.safety_abort=False;t._sim_step=0
   t.last_action_result={};t.robot=NS(stop_motion=lambda:None)
   def step():t._sim_step+=1
   t._step_scene=step;t._update_render=lambda:None;t.check_success=lambda:True;t.get_obs=lambda:{}
   guard=NS(prepare=lambda control:dict(frames=[dict(arms=[],grippers=[])]*3),verify_drives=lambda compiled,index:True)
   t._get_execution_guard=lambda:guard
   if opted_in:t.policy_check_success=lambda:False
   self.assertTrue(t._take_checked_triarm_controls({},save_freq=None,policy=True))
   self.assertEqual(t._sim_step,3 if opted_in else 1)
   self.assertEqual(t.eval_success,not opted_in)
 def task(self):
  t=stack_blocks_triarm();t._policy_contact_enabled=True;t._triarm_contact=NS(_policy_scope=None)
  t.robot=NS()
  for side in ('left','right','third'):
   setattr(t.robot,side+'_original_pose',[0.,0.,1.,1.,0.,0.,0.])
   setattr(t.robot,'get_'+side+'_ee_pose',lambda:[0.,0.,1.,1.,0.,0.,0.])
  return t
 def test_stack_success_does_not_finish_before_measured_home(self):
  t=self.task();fn=getattr(t,'policy_check_success',None);self.assertIsNotNone(fn)
  with patch.object(FactoryProbe,'check_success',return_value=True):
   self.assertTrue(fn())
   t.robot.get_third_ee_pose=lambda:[0.,0.,.9,1.,0.,0.,0.]
   self.assertFalse(fn())
 def test_active_packet_cannot_be_cut_short_by_completion(self):
  t=self.task();fn=getattr(t,'policy_check_success',None);self.assertIsNotNone(fn)
  with patch.object(FactoryProbe,'check_success',return_value=True):
   t._triarm_contact._policy_scope='move';self.assertFalse(fn())
 def test_home_requires_actual_stack_success(self):
  t=self.task();fn=getattr(t,'policy_check_success',None);self.assertIsNotNone(fn)
  with patch.object(FactoryProbe,'check_success',return_value=False):self.assertFalse(fn())
 def test_home_quaternion_sign_equivalence_and_invalid_feedback(self):
  t=self.task();fn=getattr(t,'policy_check_success',None);self.assertIsNotNone(fn)
  with patch.object(FactoryProbe,'check_success',return_value=True):
   t.robot.get_third_ee_pose=lambda:[0.,0.,1.,-1.,0.,0.,0.];self.assertTrue(fn())
   t.robot.get_third_ee_pose=lambda:[0.,0.,1.,0.,0.,0.,0.];self.assertFalse(fn())
   t.robot.get_third_ee_pose=lambda:[float('nan'),0.,1.,1.,0.,0.,0.];self.assertFalse(fn())
if __name__=='__main__':unittest.main()
