import unittest
import numpy as np
from envs.robot.triarm_parallel import synchronized_controls, MotionAudit
from tests.test_triarm_execution import robot_fixture
from envs.robot.triarm_execution import compile_controls

class ParallelMotionTests(unittest.TestCase):
    def plans(self):
        return {s:dict(status='Success',position=np.full((n,2),.2),velocity=np.full((n,2),.1))
                for s,n in zip(('left','right','third'),(3,5,7))}
    def test_same_tick_start_native_timing_shorter_hold(self):
        plans=self.plans();controls=synchronized_controls(plans)
        compiled=compile_controls(robot_fixture(),controls)
        self.assertEqual(len(compiled['frames']),7)
        self.assertEqual([x[0] for x in compiled['frames'][0]['arms']],['left','right','arm_2'])
        self.assertEqual([x[0] for x in compiled['frames'][5]['arms']],['arm_2'])
        np.testing.assert_array_equal(compiled['frames'][2]['arms'][0][2],[0,0])
        plans['left']['position'][:]=99
        self.assertEqual(controls['left_arm']['position'][0,0],.2)
    def test_reject_failed_nonfinite_or_masked_plan(self):
        for change in ({'status':'Failed'},{'position':[[float('nan'),0]]},{'update_mask':[True]*3}):
            plans=self.plans();plans['left'].update(change)
            with self.assertRaises(ValueError):synchronized_controls(plans)
    def test_measured_overlap_not_command_overlap(self):
        audit=MotionAudit()
        for i in range(101):audit.sample(i,.004,{s:np.array([i*.001,0]) for s in ('left','right','third')},'lift')
        result=audit.summary()
        self.assertAlmostEqual(result['lift']['three_arm_seconds'],.4)
        self.assertAlmostEqual(result['lift']['longest_three_arm_seconds'],.4)
    def test_sequential_motion_does_not_pass_overlap(self):
        audit=MotionAudit()
        for i in range(301):
            q={s:np.array([min(max(i-j*100,0),100)*.001,0]) for j,s in enumerate(('left','right','third'))}
            audit.sample(i,.004,q,'transport')
        self.assertEqual(audit.summary()['transport']['three_arm_seconds'],0)
    def test_reset_gap_nonfinite_and_phase_boundary(self):
        audit=MotionAudit();q={s:np.zeros(2) for s in ('left','right','third')}
        audit.sample(1,.004,q,'a');audit.sample(2,.004,{s:v+.1 for s,v in q.items()},'b')
        self.assertEqual(audit.summary()['b']['three_arm_seconds'],0)
        with self.assertRaises(ValueError):audit.sample(2,.004,q,'b')
        with self.assertRaises(ValueError):audit.sample(3,.004,{**q,'third':[float('nan')]},'b')

if __name__=='__main__':unittest.main(verbosity=2)
