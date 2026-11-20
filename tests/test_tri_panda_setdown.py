import unittest
from types import SimpleNamespace as NS
import numpy as np
import test_triarm_contact_local_motion as fixture

class PandaSetdownTests(unittest.TestCase):
    def setUp(self):
        fixture.LocalMotionTests.setUp(self)
        self.q=np.insert(self.q,6,.3);self.live=self.q.copy();self.model_q=self.q.copy()
        self.limits=np.insert(self.limits,6,[-2,2],axis=0)
        joints=[NS(get_name=lambda i=i:'joint'+str(i)) for i in range(1,10)]
        self.art.get_active_joints=lambda:joints;self.task.robot.third_arm_joints=joints[:7]
        self.link.name='link6'
        original=self.art.get_links
        links=original();links[0].name='base'
        self.art.get_links=lambda:links
    run_plan=fixture.LocalMotionTests.run_plan
    def test_seventh_joint_preserved_through_plan_and_saved_path(self):
        p=self.run_plan();self.assertEqual(p['position'].shape,(151,7))
        np.testing.assert_allclose(p['position'][:,6],.3)
        q=fixture.module.plan_setdown(self.task,self.entry,self.target,feedback=True,
            reference=[0,0,1,1,0,0,0],descent=.0005,recorded_plan=p)
        np.testing.assert_array_equal(q['position'],p['position'])
        np.testing.assert_array_equal(self.live,self.q)
    def test_slow_top_path_rechecks_all_seven_joint_values(self):
        from envs.task_support.stack_blocks_triarm.top_setdown import retime_checked_setdown
        p=self.run_plan(feedback=False)
        q=retime_checked_setdown(self.task,self.entry,self.target,p)
        self.assertEqual(q['position'].shape[1],7)
        self.assertGreater(len(q['position']),len(p['position']))
        np.testing.assert_allclose(q['position'][:,6],.3)
    def test_wrong_width_saved_path_rejected(self):
        p=dict(status='Success',position=np.zeros((151,6)),velocity=np.zeros((151,6)))
        with self.assertRaises(ValueError):
            fixture.module.plan_setdown(self.task,self.entry,self.target,feedback=True,
                reference=[0,0,1,1,0,0,0],descent=.0005,recorded_plan=p)

if __name__=='__main__':unittest.main()
