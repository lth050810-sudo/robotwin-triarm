import contextlib,io,json,tempfile,types,unittest
from pathlib import Path
from unittest.mock import Mock,patch
from scripts import collect_data
class CollectionFailureGateTest(unittest.TestCase):
 def test_replay_failure_stops_before_metadata_export_and_cache_delete(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'seed.txt').write_text('0')
   task=Mock();task.plan_success=False;task.safety_abort=False;task.check_success.return_value=False
   task.load_tran_data.return_value={'left_joint_path':[],'right_joint_path':[]};task.play_once.return_value={'info':{}}
   args=dict(task_name='fake',save_path=d,use_seed=True,collect_data=True,episode_num=1,clear_cache_freq=1,robot_mode='dual_arm')
   with patch.object(collect_data,'build_episode_instructions',return_value={'seen':['task']}) as instruction,contextlib.redirect_stdout(io.StringIO()):
    with self.assertRaises(RuntimeError):collect_data.run(task,args)
   task.merge_pkl_to_hdf5_video.assert_not_called();task.remove_data_cache.assert_not_called();instruction.assert_not_called()
   self.assertFalse((root/'scene_info.json').exists())
 def test_legacy_converter_overwrite_flag_rejected_without_io(self):
  from scripts.process_data_xpolicylab import convert_job,DatasetJob
  with self.assertRaises(ValueError):convert_job(types.SimpleNamespace(overwrite=True),DatasetJob('x','y'))
if __name__=='__main__':unittest.main()
