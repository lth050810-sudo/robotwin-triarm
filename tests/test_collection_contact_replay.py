import types,unittest
from scripts.collection_contract import contact_summary
class ContactReplayTest(unittest.TestCase):
 def task(self):
  events=[dict(event=e,arm='arm_'+str(i),step=i*10+j) for i in range(3) for j,e in enumerate(('HELD','FREE'))]
  c=types.SimpleNamespace(events=events,book=types.SimpleNamespace(failure=None),active_entries=lambda:[])
  return types.SimpleNamespace(robot_mode='tri_arm',_triarm_contact=c,safety_abort=False)
 def test_completed_contacts_reported_without_tokens(self):
  result=contact_summary(self.task());self.assertEqual(result['completed_arms'],['arm_0','arm_1','arm_2'])
 def test_missing_release_or_hold_rejects_success(self):
  for event in ('HELD','FREE'):
   t=self.task();t._triarm_contact.events=[x for x in t._triarm_contact.events if not(x['arm']=='arm_2' and x['event']==event)]
   with self.assertRaises(ValueError):contact_summary(t)
 def test_wrong_event_order_rejected(self):
  t=self.task();t._triarm_contact.events.reverse()
  with self.assertRaises(ValueError):contact_summary(t)
 def test_active_or_faulted_hold_rejected(self):
  for active,fault in (([object()],None),([], 'bad contact')):
   t=self.task();t._triarm_contact.active_entries=lambda:active;t._triarm_contact.book.failure=fault
   with self.assertRaises(ValueError):contact_summary(t)
 def test_safety_abort_rejects(self):
  t=self.task();t.safety_abort=True
  with self.assertRaises(ValueError):contact_summary(t)
 def test_dual_without_controller_remains_compatible(self):
  self.assertIsNone(contact_summary(types.SimpleNamespace(robot_mode='dual_arm')))
if __name__=='__main__':unittest.main()
