import unittest,numpy as np
import test_triarm_contact_controller as fixtures
from envs.task_support.stack_blocks_triarm.policy_contact import PolicyContactController

class SupportEvidenceTests(unittest.TestCase):
 def setUp(self):
  self.f=fixtures.ControllerTests();self.f.setUp();self.addCleanup(self.f.doCleanups)
  self.f.begin();self.e=self.f.entry;self.support=self.e['support']
  self.c=PolicyContactController.__new__(PolicyContactController)
  self.c.__dict__.update(self.f.manager.__dict__)
  self.point=self.f.contacts[0].points[0]
 def near_empty(self):
  self.point.separation=.00002;self.point.impulse=np.zeros(3)
  self.f.target.body.linear_velocity=np.array([0.,0.,-.005094195])
 def test_positive_gap_without_impulse_cannot_authorize_or_report_a_push(self):
  self.near_empty()
  try:actual,allowed,force=self.c._check_support(self.e,self.support)
  except ValueError as error:self.fail('Non-contact treated as pushing: '+str(error))
  self.assertFalse(actual);self.assertFalse(allowed);self.assertEqual(force,0.)
 def test_real_contact_keeps_original_downward_velocity_rejection(self):
  self.near_empty();self.point.separation=0.
  with self.assertRaisesRegex(ValueError,'Pickup support allows lift'):self.c._check_support(self.e,self.support)
 def test_positive_gap_with_native_impulse_is_still_actual_contact(self):
  self.near_empty();self.point.impulse=np.array([0.,0.,.00004])
  with self.assertRaisesRegex(ValueError,'Pickup support allows lift'):self.c._check_support(self.e,self.support)
 def test_microscopic_positive_impulse_still_checks_downward_push(self):
  self.near_empty();self.point.impulse=np.array([0.,0.,1e-9])
  with self.assertRaisesRegex(ValueError,'Pickup support allows lift'):self.c._check_support(self.e,self.support)
 def test_fast_near_approach_remains_rejected_without_impulse(self):
  self.near_empty();self.f.target.body.linear_velocity[2]=-.200001
  with self.assertRaisesRegex(ValueError,'Support approach too fast'):self.c._check_support(self.e,self.support)
 def test_calibrated_near_approach_does_not_create_contact_authority(self):
  for speed in (.101,.106,.2):
   self.near_empty();self.f.target.body.linear_velocity[2]=-speed
   with self.subTest(speed=speed):
    actual,allowed,force=self.c._check_support(self.e,self.support)
    self.assertFalse(actual);self.assertFalse(allowed);self.assertEqual(force,0.)
 def test_near_contact_outside_support_region_remains_rejected(self):
  self.near_empty();self.f.target.body.linear_velocity[:]=0.
  original=self.c._corners
  self.c._corners=lambda e:original(e)+np.array([10.,0.,0.])
  with self.assertRaisesRegex(ValueError,'outside registered support'):self.c._check_support(self.e,self.support)
 def test_force_depth_and_normal_guards_remain_active(self):
  for kind in ('force','depth','normal'):
   self.near_empty();self.point.normal=np.array([0.,0.,1.])
   if kind=='force':self.point.impulse=np.array([0.,0.,.05])
   elif kind=='depth':self.point.separation=-.002
   else:self.point.normal=np.array([1.,0.,0.])
   with self.subTest(kind=kind),self.assertRaises(ValueError):self.c._check_support(self.e,self.support)
 def test_fcl_collision_without_actual_support_evidence_is_not_exempted(self):
  from mplib.sapien_utils.conversion import convert_object_name
  self.near_empty();self.f.target.body.linear_velocity[:]=0.
  answer=dict(collisions=[(self.e['key'],convert_object_name(self.f.table))],warnings=[],checked_pairs=1)
  with self.assertRaisesRegex(ValueError,'Native collision has no valid controlled-contact evidence'):
   fixtures.ContactController.classify_current(self.c,answer)
 def test_legacy_expert_near_contact_semantics_are_unchanged(self):
  self.near_empty()
  with self.assertRaisesRegex(ValueError,'Pickup support allows lift'):self.f.manager._check_support(self.e,self.support)
 def test_placement_keeps_calibrated_near_contact_semantics(self):
  self.near_empty();self.support.kind='placement';self.f.target.body.linear_velocity=np.zeros(3)
  actual,allowed,force=self.c._check_support(self.e,self.support)
  self.assertFalse(actual);self.assertTrue(allowed);self.assertEqual(force,0.)
if __name__=='__main__':unittest.main()
