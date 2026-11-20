import tempfile,unittest
from pathlib import Path
import h5py,numpy as np
from test_recording_hdf5_semantics import fixture
from envs.utils.pkl2hdf5 import create_xpolicylab_hdf5
from scripts.collection_validation import validate_episode
class EpisodeValidationTest(unittest.TestCase):
 def make(self,path,tri=True,legacy=False):
  d=fixture(tri=tri,legacy=legacy)
  for name in ('left_camera','right_camera')+(('third_camera',) if tri else ()):
   d['observation'][name]=d['observation']['head_camera']
  create_xpolicylab_hdf5(d,path,['sort blocks'],15)
 def test_valid_triarm_measured_data(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'e.hdf5';self.make(p)
   result=validate_episode(p,('left','right','arm_2'))
   self.assertEqual(result['transitions'],2);self.assertEqual(result['arms'],['left','right','arm_2'])
 def test_valid_dual_measured_data(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'e.hdf5';self.make(p,tri=False)
   self.assertEqual(validate_episode(p,('left','right'))['transitions'],2)
 def test_missing_third_corrupt_time_semantics_and_values_rejected(self):
  for kind in ('third','camera','time','semantics','nan','next_state','image'):
   with self.subTest(kind=kind),tempfile.TemporaryDirectory() as t:
    p=Path(t)/'e.hdf5';self.make(p)
    with h5py.File(p,'r+') as f:
     if kind=='third':del f['action/arm_2_joint_states']
     elif kind=='camera':del f['vision/cam_third_wrist']
     elif kind=='time':f['timing/action_time'][0]=0
     elif kind=='semantics':f['state'].attrs['semantics']='legacy_command_proxy'
     elif kind=='nan':f['state/left_arm_joint_states'][0,0]=np.nan
     elif kind=='next_state':f['next_state/right_arm_joint_states'][0,0]=20
     elif kind=='image':f['vision/cam_head/colors'][0]=b'invalid'
    with self.assertRaises(ValueError):validate_episode(p,('left','right','arm_2'))
 def test_new_collection_cannot_mislabel_legacy_data(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'e.hdf5';self.make(p,tri=False,legacy=True)
   with self.assertRaises(ValueError):validate_episode(p,('left','right'))
 def test_explicit_robot_joint_dimensions_are_checked(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'e.hdf5';self.make(p)
   with self.assertRaises(ValueError):validate_episode(p,('left','right','arm_2'),expected_joint_dims=[7,6,6])
 def test_non_six_joint_dual_format_is_supported(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'e.hdf5';d=fixture(tri=False)
   for group in ('joint_action','joint_state','control_target'):
    for arm in ('left_arm','right_arm'):d[group][arm]=np.pad(d[group][arm],((0,0),(0,1)))
   for name in ('left_camera','right_camera'):d['observation'][name]=d['observation']['head_camera']
   create_xpolicylab_hdf5(d,p,['task'],15)
   self.assertEqual(validate_episode(p,('left','right'),expected_joint_dims=[7,7])['transitions'],2)
if __name__=='__main__':unittest.main()
