"""Fail-fast orchestration tests; real synchronization is verified in simulation."""
import importlib
import unittest
import numpy as np
from types import SimpleNamespace as S

class FlowFixture:
    BLOCKS=('block_0','block_1','block_2')
    def __init__(self, fail=None):
        self.fail=fail;self.events=[];self.states=['FREE']*3;self.plan_success=True;self.safety_abort=False
        self._sim_step=0;self.positions=[np.array([i,0.,.765]) for i in range(3)]
        for i,n in enumerate(self.BLOCKS):setattr(self,n,S(get_pose=lambda i=i:S(p=self.positions[i])))
        self._triarm_contact=S(seal_foundation=lambda:self.events.append('seal0'),seal_middle=lambda:self.events.append('seal1'))
    def record_stage(self,label):
        self.events.append(label)
        return {'states':self.states.copy()}
    def approach_all(self,stage):self.events.append('approach');return self.fail!='approach'
    def close_all(self):self.events.append('close');self.states=['HELD']*3;return self.fail!='close'
    def sync_lift(self,mode):
        self.events.append(mode)
        if mode=='lift':
            for p in self.positions:p[2]+=.1
        return self.fail!=mode
    def park_waiting_green(self):return True
    def prepare_top_transport(self):return True
    def stage_top_for_placement(self):return True
    def get_sort_target(self,arm):return None
    def place_actor(self,actor,arm,**kw):return ('place',int(arm.canonical[-1]))
    def cube_lift(self,arm):return ('retreat',int(arm.canonical[-1]))
    def back_to_origin(self,arm):return ('home',int(arm.canonical[-1]))
    def move(self,command):
        kind,i=command
        if self.fail==kind+str(i):return False
        if kind=='place':self.states[i]='FREE'
        self.events.append(kind+str(i));return True
    def _step_scene(self):self._sim_step+=1
    def check_success(self):return self.fail!='success'

class ExpertTests(unittest.TestCase):
    def flow(self):
        try:return importlib.import_module('envs.task_support.stack_blocks_triarm.expert').play_stack
        except ModuleNotFoundError as exc:self.fail(str(exc))
    def test_complete_flow_keeps_waiting_objects_held_until_their_turn(self):
        task=FlowFixture();self.flow()(task)
        self.assertEqual([e for e in task.events if e.startswith('place')],['place0','place1','place2'])
        self.assertLess(task.events.index('close'),task.events.index('prelift'))
        self.assertLess(task.events.index('lift'),task.events.index('place0'))
        self.assertEqual(task._sim_step,125)
        self.assertEqual(task.states,['FREE']*3)
    def test_rejected_motion_stops_before_later_arms_release(self):
        task=FlowFixture('place1')
        with self.assertRaises(ValueError):self.flow()(task)
        self.assertEqual(task.states,['FREE','HELD','HELD'])
        self.assertNotIn('place2',task.events)
    def test_failed_closure_does_not_start_lift(self):
        task=FlowFixture('close')
        with self.assertRaises(ValueError):self.flow()(task)
        self.assertNotIn('prelift',task.events)
    def test_final_predicate_rejection_is_not_converted_to_success(self):
        task=FlowFixture('success')
        with self.assertRaises(ValueError):self.flow()(task)

if __name__=='__main__':unittest.main()
