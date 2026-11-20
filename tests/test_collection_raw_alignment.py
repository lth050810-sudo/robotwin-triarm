import pickle,tempfile,unittest
from pathlib import Path
import numpy as np
from test_recording_hdf5_semantics import fixture,to_frame
from envs.utils.pkl2hdf5 import create_xpolicylab_hdf5
from scripts.collection_validation import verify_against_cache
class RawAlignmentTest(unittest.TestCase):
 def test_raw_pose_or_image_mismatch_is_detected(self):
  for kind in ('pose','image','target'):
   with self.subTest(kind=kind),tempfile.TemporaryDirectory() as d:
    p=Path(d);data=fixture();create_xpolicylab_hdf5(data,p/'e.h5',['task'],15)
    for i in range(3):
     frame=to_frame(data,i)
     if i==1:
      if kind=='pose':frame['ee_state']['arm_2_endpose'][0]+=.1
      elif kind=='image':frame['observation']['head_camera']['rgb'][:]=255
      else:frame['control_target']['arm_2'][0]+=.1
     with (p/(str(i)+'.pkl')).open('wb') as f:pickle.dump(frame,f)
    with self.assertRaises(ValueError):verify_against_cache(p/'e.h5',p)
if __name__=='__main__':unittest.main()
