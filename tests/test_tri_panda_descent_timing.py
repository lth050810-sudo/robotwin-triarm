import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from envs.task_support.stack_blocks_triarm.two_layer import StackController
from envs.task_support.stack_blocks_triarm.staged_cube import StagedController


class PandaDescentTimingTests(unittest.TestCase):
    def run_control(self,arm,kind):
        c=object.__new__(StackController);c._secure_entry=None;c.events=[];c.task=NS(_sim_step=10)
        side=('left','right','third')[arm]
        c.active_action=None if kind is None else (kind,dict(index=arm,side=side,arm='arm_'+str(arm)))
        q=np.linspace(np.zeros(7),np.ones(7)*.1,31)
        source=dict(status='Success',position=q,velocity=np.gradient(q,.004,axis=0))
        control={side+'_arm':source}
        with patch.object(StagedController,'_prepare_holding',lambda self,control:control):
            result=c._prepare_holding(control)
        return source,result[side+'_arm'],c

    def test_explicit_left_and_right_descent_is_slowed_without_changing_path(self):
        for arm in (0,1):
            with self.subTest(arm=arm):
                source,result,c=self.run_control(arm,'descent')
                self.assertEqual(len(result['position']),121)
                np.testing.assert_allclose(result['position'][::4],source['position'])
                self.assertLessEqual(np.max(abs(result['velocity'])),np.max(abs(source['velocity']))/4+1e-12)
                self.assertEqual(c.events[-1]['factor'],4)

    def test_ordinary_policy_move_has_no_expert_timing_transform(self):
        for arm in range(3):
            source,result,c=self.run_control(arm,None)
            self.assertIs(result,source);self.assertEqual(c.events,[])

    def test_third_verified_local_plan_is_not_retimed_twice(self):
        source,result,c=self.run_control(2,'descent')
        self.assertIs(result,source);self.assertEqual(c.events,[])

if __name__=='__main__':unittest.main()
