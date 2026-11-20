import json,pickle,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from scripts.collection_pipeline import run_fixed_collection
from scripts.collection_contract import replay_arguments
from test_collection_pipeline import FakeTask
class PartialFailure(FakeTask):
 def __init__(self,phase='planning',existing=False):super().__init__();self.phase=phase;self.existing=existing
 def play_once(self):
  info=super().play_once()
  if self.phase==('planning' if self.need_plan else 'replay'):
   if self.existing:
    p=Path(self.save_dir)/'failure_evidence/planning_partial_trajectory.pkl';p.parent.mkdir();p.write_bytes(b'KEEP')
   raise RuntimeError('native planning/execution failure')
  return info
 def close_env(self,clear_cache=False):
  for side in ('left','right','third'):setattr(self,side+'_joint_path',[])
  super().close_env(clear_cache)
class FailedTrajectoryTest(unittest.TestCase):
 def args(self):return dict(robot_mode='tri_arm',arm_joint_dims=[6,6,6],task_name='fake')
 def fail(self,t,p):
  with self.assertRaisesRegex(RuntimeError,'^native planning/execution failure$'):
   run_fixed_collection(t,self.args(),[2],p,instruction_builder=lambda *a:{'seen':['sort']})
  return json.loads((p/'run.json').read_text())['episodes'][0]['phases'][t.phase]
 def test_failed_planning_and_replay_save_cache_before_close_and_reject_replay(self):
  for phase in ('planning','replay'):
   with self.subTest(phase=phase),tempfile.TemporaryDirectory() as d:
    p=Path(d)/'new';row=self.fail(PartialFailure(phase),p);record=row['failed_trajectory']
    with (p/'pending/seed_2'/record['path']).open('rb') as f:payload=pickle.load(f)
    self.assertFalse(payload['accepted']);self.assertFalse(payload['replayable']);self.assertEqual(payload['seed'],2)
    for side in ('left','right','third'):
     self.assertEqual(len(payload['partial_trajectories'][side+'_joint_path']),1)
     self.assertEqual(payload['cache_counts'][side],{'plans':1,'consumed':0 if phase=='planning' else 1})
    self.assertEqual(row['failed_trajectory_counts'],payload['cache_counts'])
    with self.assertRaises(ValueError):replay_arguments(self.args(),payload)
    self.assertFalse((p/'episodes/seed_2').exists())
 def test_diagnostic_write_failure_never_masks_original_failure(self):
  with tempfile.TemporaryDirectory() as d,patch('scripts.collection_pipeline._save_failed_trajectory',create=True,side_effect=OSError('evidence disk failure')):
   row=self.fail(PartialFailure(),Path(d)/'new')
   self.assertIn('evidence disk failure',row['failed_trajectory_error'])
   self.assertIn('native planning/execution failure',row['error'])
 def test_existing_failure_artifact_is_not_overwritten(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'new';row=self.fail(PartialFailure(existing=True),p)
   self.assertEqual((p/'pending/seed_2/failure_evidence/planning_partial_trajectory.pkl').read_bytes(),b'KEEP')
   self.assertIn('FileExistsError',row['failed_trajectory_error'])
 def test_success_path_does_not_write_failure_evidence(self):
  with tempfile.TemporaryDirectory() as d,patch('scripts.collection_pipeline._save_failed_trajectory',create=True) as save:
   result=run_fixed_collection(FakeTask(),self.args(),[2],Path(d)/'new',instruction_builder=lambda *a:{'seen':['sort']})
   self.assertTrue(result['passed']);save.assert_not_called()
if __name__=='__main__':unittest.main()
