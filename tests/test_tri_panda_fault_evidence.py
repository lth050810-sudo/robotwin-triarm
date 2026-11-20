import unittest
from tri_panda_fault_evidence import assess_fault


class FaultEvidenceTests(unittest.TestCase):
    def check(self,kind,sample,**kw):
        return assess_fault(kind,dict(sim_step=10),dict(safety_abort=True,accepted=False,sim_step=11),
                            [dict(step=11,arm='arm_0',**sample)],success=False,**kw)

    def test_force_requires_measured_overlimit_not_depth_or_reason(self):
        self.assertFalse(self.check('force',dict(invalid_finger=dict(force_N=2.,error='force or depth')))['passed'])
        self.assertTrue(self.check('force',dict(invalid_finger=dict(force_N=11.)))['passed'])
        self.assertTrue(self.check('force',dict(support_sample=dict(force_N=11.)))['passed'])

    def test_slip_requires_translation_not_rotation(self):
        self.assertFalse(self.check('slip',dict(slip_m=.001,turn_rad=.06))['passed'])
        self.assertTrue(self.check('slip',dict(slip_m=.004,turn_rad=.01))['passed'])

    def test_stale_future_other_arm_and_unstopped_evidence_rejected(self):
        injection=dict(sim_step=10);feedback=dict(safety_abort=True,accepted=False,sim_step=11)
        for sample in [dict(step=9,arm='arm_0',slip_m=.004),dict(step=12,arm='arm_0',slip_m=.004),dict(step=11,arm='arm_1',slip_m=.004)]:
            self.assertFalse(assess_fault('slip',injection,feedback,[sample],success=False)['passed'])
        self.assertFalse(assess_fault('slip',injection,dict(feedback,accepted=True),[dict(step=11,arm='arm_0',slip_m=.004)],success=False)['passed'])


if __name__=='__main__':unittest.main()
