import importlib
import unittest
import numpy as np

class LifecycleTests(unittest.TestCase):
    def make(self):
        try: module=importlib.import_module('envs.task_support.stack_blocks_triarm.lifecycle')
        except ModuleNotFoundError as exc:self.fail(str(exc))
        self.poses=np.repeat(np.eye(4)[None],3,axis=0)
        for i,m in enumerate(self.poses):m[:3,3]=[0,-.08,.765+.05*i]
        return module.TaskReleaseObservation(goal_xy=(0,-.08),table_z=.740)
    def observe(self,c,step,**kw):
        args=dict(free=[True]*3,no_arm_contact=True,fault=False);args.update(kw)
        return c.observe(step,.004,self.poses,**args)
    def test_starts_from_physics_without_expert_flag(self):
        c=self.make()
        for step in range(125):self.assertFalse(self.observe(c,step))
        self.assertTrue(self.observe(c,125))
    def test_same_step_queries_do_not_fill_window(self):
        c=self.make()
        for _ in range(300):self.assertFalse(self.observe(c,5))
        self.assertEqual(c.monitor.start_step,5)
    def test_recontact_held_fault_and_clock_gap_restart_release_window(self):
        for override in ({'no_arm_contact':False},{'free':[True,False,True]},{'fault':True}):
            c=self.make()
            for step in range(126):self.observe(c,step)
            self.assertFalse(self.observe(c,126,**override))
            for step in range(127,252):self.assertFalse(self.observe(c,step))
            self.assertTrue(self.observe(c,252))
        c=self.make()
        for step in range(126):self.observe(c,step)
        self.assertFalse(self.observe(c,999))
    def test_toppling_and_episode_reset_invalidate_success(self):
        c=self.make()
        for step in range(126):self.observe(c,step)
        self.poses[2,2,3]=.765
        self.assertFalse(self.observe(c,126))
        c.reset()
        self.assertIsNone(c.monitor)
        self.assertIsNone(c.last_step)

if __name__=='__main__':unittest.main()
