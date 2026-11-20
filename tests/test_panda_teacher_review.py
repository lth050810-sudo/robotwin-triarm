import unittest,tempfile,json,copy
from pathlib import Path
class TeacherReview(unittest.TestCase):
 def test_teacher_source_files_are_bound_and_tampering_changes_identity(self):
  from panda_teacher_evidence import source_identity
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'tests').mkdir();p=root/'tests/teacher.py';p.write_text('first')
   before=source_identity(root);self.assertIn('tests/teacher.py',before)
   p.write_text('other');self.assertNotEqual(before,source_identity(root))
 def test_last_case_source_change_cannot_pass_matrix(self):
  from panda_teacher_evidence import matrix_passed
  rows=[dict(seed=i,passed=True,source_unchanged=True) for i in range(4)]
  self.assertTrue(matrix_passed(rows,[0,1,2,3]));rows[-1]['source_unchanged']=False
  self.assertFalse(matrix_passed(rows,[0,1,2,3]))
 def test_preflight_outer_overrun_and_missing_coverage_fail(self):
  from scripts.experiment_acceptance import assess_timing
  timing=dict(current_budget_s=.1,current_returns=dict(calls=1,rejected=0,outliers=[]),preflight_budget_s=15.,statistics=dict(preflight=dict(calls=1,max_wall_s=16.)))
  self.assertFalse(assess_timing(timing,require_preflight=True)['passed'])
  timing['statistics']['preflight']['max_wall_s']=14.;self.assertTrue(assess_timing(timing,require_preflight=True)['passed'])
  timing['statistics']={};self.assertFalse(assess_timing(timing,require_preflight=True)['passed'])
 def fixture(self,state='HELD'):
  sample=dict(step=1,arm='arm_0',state=state,fingers=[dict(force_N=1.,depth_m=0.)]*2,support_sample=None)
  if state=='HELD':sample.update(slip_m=0.,turn_rad=0.)
  return dict(step=1,states=[state,'FREE','FREE'],samples=[sample,None,None])
 def test_complete_state_appropriate_contact_data_required(self):
  from panda_teacher_evidence import validate_safety_samples
  row=self.fixture();validate_safety_samples(row,['HELD','FREE','FREE'])
  for mutation in ('slots','fingers','slip','turn','nonfinite','force'):
   bad=copy.deepcopy(row)
   if mutation=='slots':bad['samples']=[]
   elif mutation=='fingers':bad['samples'][0]['fingers']=[]
   elif mutation in ('slip','turn'):bad['samples'][0].pop(mutation+'_m' if mutation=='slip' else 'turn_rad')
   elif mutation=='nonfinite':bad['samples'][0]['turn_rad']=float('nan')
   else:bad['samples'][0]['fingers'][0]['force_N']=11.
   with self.subTest(mutation=mutation),self.assertRaises(ValueError):validate_safety_samples(bad,['HELD','FREE','FREE'])
 def test_only_real_acquisition_transition_may_omit_held_slip(self):
  from panda_teacher_evidence import validate_safety_samples
  row=self.fixture('CLOSING');row['states'][0]='HELD'
  validate_safety_samples(row,['CLOSING','FREE','FREE'])
  with self.assertRaises(ValueError):validate_safety_samples(row,['HELD','FREE','FREE'])
 def test_nominal_start_is_a_predeclared_explicit_request(self):
  from panda_teacher_evidence import partition_nominal_setdown
  script=[dict(kind='move',action_type='qpos',action=[0.]*24,holding=[],support_arms=[0,1,2],label='place_2:'+str(i)) for i in (150,250,300)]
  trace=[dict(step=200,arm_feedback=[dict(tracking=dict(target=[float(i)]*7)) for i in range(3)],jaws=[dict(targets=[.02,.02])]*3)]
  event=[dict(event='local_setdown_plan',arm='arm_2',feedback=False,step=200)]
  result,proof=partition_nominal_setdown(script,trace,event)
  self.assertEqual([p['label'] for p in result],['place_2_approach:150','place_2_approach:200','place_2:250','place_2:300'])
  self.assertEqual(proof['nominal_reference_start'],200)
