import unittest
import numpy as np
from unittest.mock import patch
from tests import test_triarm_parallel_contact as fixtures
from envs.robot.triarm_contact import ContactController

class ParallelHoldingTests(unittest.TestCase):
    setUp=fixtures.ParallelContactTests.setUp
    contact=fixtures.ParallelContactTests.contact
    start=fixtures.ParallelContactTests.start
    def held(self):
        ops,c=self.start();self.manager.begin_group(ops,c)
        for step in range(1,22):
            self.task._sim_step=step
            for e in self.entries:self.manager.book.observe(e['entity'],step=step,dt=.004,bilateral=True,separated=False,stable=True)
        self.manager.finish_group(True)
        for e in self.entries:e['art'].get_qpos=lambda:np.array([.0185,.0185])
    def controls(self):
        return {e['side']+'_arm':dict(status='Success',position=np.zeros((3,2)),velocity=np.zeros((3,2))) for e in self.entries}
    def test_three_first_holds_written_once_without_retiming(self):
        self.held();control=self.controls();result=self.manager.begin_group([],control)
        for e in self.entries:
            self.assertIs(result[e['side']+'_arm'],control[e['side']+'_arm'])
            self.assertEqual(result[e['side']+'_gripper']['num_step'],1)
            self.assertEqual(e['joints'][0][0].limit,3)
        self.manager.validate_controls(result,False);self.manager.finish_group(True)
        with self.assertRaises(ValueError):self.manager.validate_controls(result,False)
        again=self.manager.begin_group([],control)
        self.assertEqual(set(again),set(control))
    def test_asymmetric_second_hold_faults_entire_group(self):
        self.held();self.entries[1]['art'].get_qpos=lambda:np.array([.018,.021])
        with self.assertRaises(ValueError):self.manager.begin_group([],self.controls())
        self.assertIsNotNone(self.manager.book.failure)
    def test_no_operation_cannot_authorize_external_gripper_update(self):
        self.held()
        with self.assertRaises(ValueError):self.manager.begin_group([],{'left_gripper':dict(result=[1.],num_step=1,per_step=0.)})
    def test_all_support_approaches_precede_any_release(self):
        self.held();m=self.manager;operations=[];controls={};calls=[]
        from types import SimpleNamespace as NS
        for e in self.entries:
            e['support']=NS(kind='placement')
            op=object();m.operations[op]=('release',e,e['record'].generation,1000);operations.append(op)
            controls[e['side']+'_gripper']=dict(result=np.r_[np.linspace(1-1e-9,1,200),np.ones(100)].tolist(),num_step=300,per_step=1e-9/200)
        def approach(manager,e):
            self.assertTrue(all(x['record'].state=='HELD' for x in self.entries));calls.append(e['arm'])
        with patch.object(ContactController,'_approach_support',approach),patch.object(m,'_check_support',return_value=(True,True,1.)):
            result=m.begin_group(operations,controls)
        self.assertEqual(len(calls),3);self.assertEqual([e['record'].state for e in self.entries],['RELEASING']*3)
        m.validate_controls(result,False)
        with self.assertRaises(ValueError):m.finish_group(True)
        self.assertIsNotNone(m.book.failure)

if __name__=='__main__':unittest.main(verbosity=2)
