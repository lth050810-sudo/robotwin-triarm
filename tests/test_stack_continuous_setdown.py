import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
import test_tri_panda_setdown as fixtures
from envs.task_support.stack_blocks_triarm.top_setdown import retime_checked_setdown
from envs.task_support.stack_blocks_triarm.three_layer import ThreeLayerController
from envs.task_support.stack_blocks_triarm.two_layer import StackController


class ContinuousSetdownTests(unittest.TestCase):
    def setUp(self):
        fixtures.PandaSetdownTests.setUp(self)
        self.task.factory_task_version='factory-stack-v1';self.task.factory_phase='place_2'
        self.task._policy_contact_enabled=False;self.task.eval_mode=False

    run_plan=fixtures.PandaSetdownTests.run_plan

    def controller(self):
        c=object.__new__(ThreeLayerController);c.task=self.task
        self.task.block_2=NS(actor=object());self.entry['entity']=self.task.block_2.actor
        surface=object();self.entry['support'].surface=surface;c.middle={'entity':surface}
        c._middle=lambda:None;c._entry=lambda actor,arm:self.entry
        c.book=NS(record=lambda actor:NS(state='HELD'))
        c.top_registered=True;c.active_action=('placement',self.entry);c._slow_approach_pending=False
        c.events=[]
        return c

    def test_expert_preserves_original_one_second_setdown_and_fk_check(self):
        p=self.run_plan(feedback=False)
        q=retime_checked_setdown(self.task,self.entry,self.target,p,factor=1)
        self.assertEqual(len(q['position']),251)
        np.testing.assert_array_equal(q['position'],p['position'])
        np.testing.assert_array_equal(q['velocity'],p['velocity'])
        p['position'][100,2]+=.002
        with self.assertRaises(ValueError):retime_checked_setdown(self.task,self.entry,self.target,p,factor=1)

    def test_factor_one_cannot_retime_policy_eval_or_other_task(self):
        p=self.run_plan(feedback=False)
        for field,value in [('factory_task_version','other'),('factory_phase','withdraw_2'),
                            ('_policy_contact_enabled',True),('eval_mode',True)]:
            old=getattr(self.task,field);setattr(self.task,field,value)
            with self.subTest(field=field),self.assertRaises(ValueError):
                retime_checked_setdown(self.task,self.entry,self.target,p,factor=1)
            setattr(self.task,field,old)

    def test_unscaled_path_rejects_corrupt_velocity(self):
        p=self.run_plan(feedback=False);p['velocity'][50,0]+=.01
        with self.assertRaisesRegex(ValueError,'velocity'):
            retime_checked_setdown(self.task,self.entry,self.target,p,factor=1)

    def test_actual_nominal_controller_selects_expert_only_factor(self):
        c=self.controller();p=self.run_plan(feedback=False)
        for policy,evaluation,expected in [(False,False,1),(True,False,4),(False,True,4)]:
            self.task._policy_contact_enabled=policy;self.task.eval_mode=evaluation
            with patch('envs.task_support.stack_blocks_triarm.three_layer.retime_checked_setdown',return_value=p) as retime:
                c._retime_setdown(self.entry,self.target,p)
            self.assertEqual(retime.call_args.kwargs.get('factor'),expected)
        with patch('envs.task_support.stack_blocks_triarm.three_layer.retime_checked_setdown') as retime:
            self.assertIs(c._retime_setdown(self.entry,self.target,p,feedback=True),p)
            retime.assert_not_called()

    def test_actual_short_approach_preserves_expert_but_not_policy_timing(self):
        c=self.controller();p=dict(status='Success',position=np.zeros((31,7)),velocity=np.zeros((31,7)))
        for policy,expected in [(False,31),(True,121)]:
            self.task._policy_contact_enabled=policy
            with patch.object(StackController,'_prepare_holding',return_value={'third_arm':p}):
                result=c._prepare_holding({'third_arm':p})
            self.assertEqual(len(result['third_arm']['position']),expected)


if __name__=='__main__':unittest.main()
