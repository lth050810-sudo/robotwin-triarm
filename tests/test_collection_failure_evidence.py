import json,tempfile,unittest,types
from pathlib import Path
from test_collection_pipeline import FakeTask
from scripts.collection_pipeline import run_fixed_collection
class FailureEvidenceTest(unittest.TestCase):
 def test_failure_keeps_native_contact_evidence_before_scene_close(self):
  class Failure(FakeTask):
   def setup_demo(self,**kw):
    super().setup_demo(**kw)
    self._triarm_contact=types.SimpleNamespace(events=[{'event':'support_approach','gap_m':.0005}],history=[{'step':100}],last_sample={'step':100,'arm':'arm_1'},entries={})
   def close_env(self,clear_cache=False):self._triarm_contact=None;super().close_env(clear_cache)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'new';t=Failure(fail='planning')
   with self.assertRaises(RuntimeError):run_fixed_collection(t,dict(robot_mode='tri_arm',arm_joint_dims=[6,6,6],task_name='fake'),[0],p)
   phase=json.loads((p/'run.json').read_text())['episodes'][0]['phases']['planning']
   self.assertEqual(phase['failure_evidence']['contact_last_sample']['arm'],'arm_1')
   self.assertEqual(phase['failure_evidence']['contact_events'][0]['gap_m'],.0005)
if __name__=='__main__':unittest.main()
