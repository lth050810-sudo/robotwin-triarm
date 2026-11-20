import copy,unittest
import numpy as np
from envs.robot.triarm_parallel import choose_schedule

class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.control={s+'_arm':dict(status='Success',position=np.array([[0.],[1.],[2.]]),velocity=np.ones((3,1))) for s in ('left','right','third')}
        self.starts={s:np.array([-.1]) for s in ('left','right','third')}
    def test_no_collision_keeps_timing_and_input(self):
        result,info=choose_schedule(self.control,self.starts,lambda c,t:dict(accepted=True,reason='SAMPLED_COLLISION_CHECK_PASSED'))
        self.assertEqual(info['delays'],{});self.assertEqual(len(result['third_arm']['position']),3)
    def test_collision_causes_bounded_wait_preserves_every_waypoint(self):
        calls=[]
        def probe(c,t):
            calls.append(t);ok=len(c['left_arm']['position'])>3
            return dict(accepted=ok,reason='SAMPLED_COLLISION_CHECK_PASSED' if ok else 'COLLISION')
        result,info=choose_schedule(self.control,self.starts,probe)
        self.assertGreater(info['delays']['left'],0)
        np.testing.assert_array_equal(result['left_arm']['position'][-3:],self.control['left_arm']['position'])
        np.testing.assert_array_equal(result['left_arm']['velocity'][-3:],self.control['left_arm']['velocity'])
        self.assertFalse(result['left_arm']['update_mask'][0]);self.assertTrue(result['left_arm']['update_mask'][-1])
        self.assertTrue(all(0<t<=15 for t in calls));self.assertEqual(len(self.control['left_arm']['position']),3)
    def test_unknown_world_timeout_never_retried(self):
        for reason in ('BUDGET_EXHAUSTED','WORLD_UNVERIFIED'):
            calls=[]
            def probe(c,t):calls.append(1);return dict(accepted=False,reason=reason)
            with self.assertRaises(ValueError):choose_schedule(self.control,self.starts,probe)
            self.assertEqual(len(calls),1)
    def test_no_solution_explicit_failure_not_serial_fallback(self):
        with self.assertRaises(ValueError):choose_schedule(self.control,self.starts,lambda c,t:dict(accepted=False,reason='COLLISION'))
    def test_recorded_schedule_rechecked_without_search(self):
        calls=[]
        def probe(c,t):calls.append(c);return dict(accepted=True,reason='SAMPLED_COLLISION_CHECK_PASSED')
        _,info=choose_schedule(self.control,self.starts,probe,recorded={'left':62})
        self.assertEqual(info['delays'],{'left':62});self.assertEqual(len(calls),1)
        with self.assertRaises(ValueError):choose_schedule(self.control,self.starts,probe,recorded={'left':999999})
    def test_cannot_retime_gripper_or_sealed_mask(self):
        self.control['left_gripper']={'result':[0.],'num_step':1,'per_step':0.}
        with self.assertRaises(ValueError):choose_schedule(self.control,self.starts,lambda c,t:{'accepted':True})

if __name__=='__main__':unittest.main(verbosity=2)
