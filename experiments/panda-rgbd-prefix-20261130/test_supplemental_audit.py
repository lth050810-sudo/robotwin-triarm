"""Adversarial post-run fixtures; no simulator or registered source is modified."""
import copy, unittest
from supplemental_audit import verify_hold_and_staging


def fixture():
    rows=[dict(payload=dict(kind='contact',duration_steps=200,requests=[
        dict(arm=f'arm_{i}',object=f'block_{i}',op='hold') for i in range(3)]),
        returned_accepted=True,observation_step=100,end_step=300,
        feedback=dict(accepted=True,safety_abort=False,executed_steps=200))]
    vision=dict(measurements=[dict(color=c,center_m=p) for c,p in zip(
        ['blue','red','green'],[[-.24,.1,.765],[.245,.095,.765],[0.,.04,.765]])])
    ee=[[-.01145,-.06201,.99015,1,0,0,0],[.245,.095,.99283,1,0,0,0],
        [.01106,.21510,1.00591,1,0,0,0]]
    return rows,vision,ee


class SupplementalAuditTests(unittest.TestCase):
    def test_genuine_complete_hold_and_staging(self):
        result=verify_hold_and_staging(*fixture())
        self.assertTrue(result['passed']);self.assertEqual(result['secure_hold_steps'],200)

    def test_held_without_secure_hold_is_not_enough(self):
        _,vision,ee=fixture()
        with self.assertRaises(ValueError):verify_hold_and_staging([],vision,ee)

    def test_short_or_failed_hold_is_not_completion(self):
        for change in ('steps','returned','feedback','missing_arm'):
            rows,v,ee=fixture()
            if change=='steps':rows[0]['end_step']=299
            if change=='returned':rows[0]['returned_accepted']=False
            if change=='feedback':rows[0]['feedback']['safety_abort']=True
            if change=='missing_arm':rows[0]['payload']['requests'].pop()
            with self.subTest(change=change),self.assertRaises(ValueError):
                verify_hold_and_staging(rows,v,ee)

    def test_each_measured_arm_must_reach_independent_target(self):
        for arm in range(3):
            rows,v,ee=fixture();ee[arm][0]+=.01
            with self.subTest(arm=arm),self.assertRaises(ValueError):verify_hold_and_staging(rows,v,ee)

    def test_nonfinite_feedback_cannot_pass(self):
        rows,v,ee=fixture();ee[1][0]=float('nan')
        with self.assertRaises(ValueError):verify_hold_and_staging(rows,v,ee)


if __name__=='__main__':unittest.main()
