import unittest
from types import SimpleNamespace as NS
import numpy as np
from envs.task_support.stack_blocks_triarm.factory_task import FactoryProbe


class PandaLiftTimingTests(unittest.TestCase):
    def task(self):
        t=object.__new__(FactoryProbe);t.robot=NS();t.plans=None;t.finished=[]
        joints=[NS(get_name=lambda i=i:str(i)) for i in range(7)]
        art=NS(get_active_joints=lambda:joints,get_qpos=lambda:np.zeros(7))
        t._triarm_contact=NS(_entry=lambda actor,arm:dict(arm=arm,art=art),
            begin_batch_motion=lambda plans,mode:setattr(t,'plans',plans) or plans,
            execute_batch_part=lambda controls:True,finish_batch=lambda ok:t.finished.append(ok))
        t.get_arm_pose=lambda arm:[0,0,1,1,0,0,0]
        for i,side in enumerate(('left','right','third')):
            setattr(t,'block_'+str(i),i);setattr(t.robot,side+'_arm_joints',joints)
            q=np.linspace(np.zeros(7),np.ones(7)*.01,21+i)
            setattr(t,side+'_move_to_pose',lambda goal,q=q:dict(status='Success',position=q,velocity=np.gradient(q,.004,axis=0)))
        return t

    def test_same_slow_factor_for_all_three_prelift_and_lift_plans(self):
        for mode in ('prelift','lift'):
            t=self.task();self.assertTrue(t.sync_lift(mode))
            for i,side in enumerate(('left','right','third')):
                plan=t.plans[side+'_arm'];self.assertEqual(len(plan['position']),4*(20+i)+1)
                np.testing.assert_allclose(plan['position'][[0,-1]],[np.zeros(7),np.ones(7)*.01])
            self.assertFalse(t.factory_native_lift);self.assertEqual(t.finished,[True])

    def test_secure_hold_remains_exactly_200_steps(self):
        t=self.task();self.assertTrue(t.sync_lift('secure'))
        for plan in t.plans.values():self.assertEqual(plan['position'].shape,(200,7))

    def test_rejection_does_not_leave_native_lift_scope(self):
        t=self.task();t._triarm_contact.execute_batch_part=lambda controls:False
        self.assertFalse(t.sync_lift('lift'));self.assertFalse(t.factory_native_lift)
        self.assertEqual(t.finished,[False])

if __name__=='__main__':unittest.main()
