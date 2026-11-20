import copy,pickle,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scripts.collection_pipeline import run_fixed_collection
from test_recording_hdf5_semantics import fixture,to_frame
from envs.utils.pkl2hdf5 import create_xpolicylab_hdf5
class FakeTask:
 def __init__(self,fail=None):self.fail=fail;self.calls=[];self.closes=0
 def setup_demo(self,**args):
  self.calls.append(copy.deepcopy(args));self.need_plan=args['need_plan'];self.save_data=args['save_data'];self.save_dir=args['save_path'];self.ep_num=args['now_ep_num'];self.robot_mode=args['robot_mode']
  self.plan_success=True;self.safety_abort=False;self._sim_step=100;self._sim_time=.4;self._sort_stable_since=0.;self._triarm_contact=None
  self.FRAME_IDX=3;self.folder_path={'cache':str(Path(self.save_dir)/'.cache'/('episode'+str(self.ep_num)))}
  for side in ('left','right','third'):setattr(self,side+'_joint_path',[]);setattr(self,side+'_cnt',0)
 def play_once(self):
  if self.fail==('planning' if self.need_plan else 'replay'):self.plan_success=False;return
  if self.need_plan:
   for side in ('left','right','third'):setattr(self,side+'_joint_path',[dict(status='Success',position=np.zeros((2,6)),velocity=np.zeros((2,6)))])
  else:
   for side in ('left','right','third'):setattr(self,side+'_cnt',len(getattr(self,side+'_joint_path')))
   d=self.data=fixture()
   for name in ('left_camera','right_camera','third_camera'):d['observation'][name]=d['observation']['head_camera']
   cache=Path(self.folder_path['cache']);cache.mkdir(parents=True)
   for i in range(3):
    with (cache/(str(i)+'.pkl')).open('wb') as f:pickle.dump(to_frame(d,i),f)
  return {'info':{}}
 def _step_scene(self):self._sim_step+=1;self._sim_time+=.004
 def _take_picture(self):pass
 def check_success(self):return self.plan_success
 def save_traj_data(self,index):
  p=Path(self.save_dir)/'_traj_data'/('episode'+str(index)+'.pkl');p.parent.mkdir(parents=True)
  with p.open('wb') as f:pickle.dump({side+'_joint_path':getattr(self,side+'_joint_path') for side in ('left','right','third')},f)
 def load_tran_data(self,index):
  with (Path(self.save_dir)/'_traj_data'/('episode'+str(index)+'.pkl')).open('rb') as f:return pickle.load(f)
 def set_path_lst(self,args):
  self.need_plan=args['need_plan']
  for side in ('left','right','third'):setattr(self,side+'_joint_path',args[side+'_joint_path'])
 def close_env(self,clear_cache=False):self.closes+=1
 def merge_pkl_to_hdf5_video(self,instructions):
  p=Path(self.save_dir)/'data'/f'episode_{self.ep_num:07d}.hdf5';p.parent.mkdir()
  create_xpolicylab_hdf5(self.data,p,instructions,15)
class PipelineTest(unittest.TestCase):
 def args(self):return dict(robot_mode='tri_arm',arm_joint_dims=[6,6,6],task_name='fake',save_freq=15)
 def test_plan_rebuild_replay_export_fixed_seed(self):
  with tempfile.TemporaryDirectory() as d:
   t=FakeTask();result=run_fixed_collection(t,self.args(),[2],Path(d)/'new',instruction_builder=lambda *a:{'seen':['sort']})
   self.assertTrue(result['passed']);self.assertEqual([c['seed'] for c in t.calls],[2,2])
   self.assertEqual([c['need_plan'] for c in t.calls],[True,False]);self.assertEqual([c['save_data'] for c in t.calls],[False,True])
   self.assertEqual(t.closes,2);self.assertEqual(result['episodes'][0]['cache_validation']['transitions_compared'],2)
   self.assertTrue((Path(d)/'new/episodes/seed_2/data/episode_0000000.hdf5').is_file())
 def test_existing_output_is_not_overwritten(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'keep';p.write_text('original');t=FakeTask()
   with self.assertRaises(FileExistsError):run_fixed_collection(t,self.args(),[0],p)
   self.assertEqual(p.read_text(),'original');self.assertEqual(t.calls,[])
 def test_failed_phase_never_publishes_or_replaces_seed(self):
  for phase in ('planning','replay'):
   with self.subTest(phase=phase),tempfile.TemporaryDirectory() as d:
    p=Path(d)/'new';t=FakeTask(fail=phase)
    with self.assertRaises(RuntimeError):run_fixed_collection(t,self.args(),[0,1],p)
    self.assertFalse((p/'episodes/seed_0').exists());self.assertTrue((p/'run.json').exists())
    self.assertEqual(set(c['seed'] for c in t.calls),{0})
 def test_invalid_seed_lists_have_no_side_effects(self):
  for seeds in ([],[0,0],[-1],[True],[.5]):
   with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'new'
    with self.assertRaises(ValueError):run_fixed_collection(FakeTask(),self.args(),seeds,p)
    self.assertFalse(p.exists())
if __name__=='__main__':unittest.main()
