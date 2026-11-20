from pathlib import Path
import tempfile,unittest
import h5py,numpy as np
from scripts.process_data_xpolicylab import convert_episode
class LegacyConversionGateTest(unittest.TestCase):
 def call(self,src,dst):
  return convert_episode(src,dst,instruction='pick',instructions=['pick'],instructions_format='json',frequency=15,same_index_action=False,keep_last_frame=False)
 def raw(self,p,kind='dual'):
  with h5py.File(p,'w') as f:
   j=f.create_group('joint_action')
   for k in ('left_arm','right_arm'):j[k]=np.zeros((3,6))
   for k in ('left_gripper','right_gripper'):j[k]=np.zeros((3,1))
   f.create_group('observation').create_group('head_camera')['rgb']=np.zeros((3,4,4,3),dtype=np.uint8)
   if kind=='tri':j['arm_2']=np.zeros((3,6))
   if kind=='new':f.create_group('joint_state');f.create_group('control_target');f.create_group('recording')
 def test_legacy_dual_still_converts(self):
  with tempfile.TemporaryDirectory() as d:
   a=Path(d)/'source.h5';b=Path(d)/'out.h5';self.raw(a)
   self.assertEqual(self.call(a,b),2)
 def test_unsupported_input_rejected_without_output(self):
  for kind in ('tri','new'):
   with self.subTest(kind=kind),tempfile.TemporaryDirectory() as d:
    a=Path(d)/'source.h5';b=Path(d)/'out.h5';self.raw(a,kind)
    with self.assertRaises(ValueError):self.call(a,b)
    self.assertFalse(b.exists())
 def test_existing_output_bytes_unchanged(self):
  with tempfile.TemporaryDirectory() as d:
   a=Path(d)/'source.h5';b=Path(d)/'out.h5';self.raw(a);b.write_bytes(b'KEEP')
   with self.assertRaises(FileExistsError):self.call(a,b)
   self.assertEqual(b.read_bytes(),b'KEEP')
 def test_invalid_legacy_input_never_publishes_partial_file(self):
  with tempfile.TemporaryDirectory() as d:
   a=Path(d)/'source.h5';b=Path(d)/'out.h5';self.raw(a)
   with h5py.File(a,'r+') as f:del f['observation']
   with self.assertRaises(KeyError):self.call(a,b)
   self.assertFalse(b.exists())
 def test_input_equal_output_is_rejected_unchanged(self):
  with tempfile.TemporaryDirectory() as d:
   a=Path(d)/'source.h5';self.raw(a);before=a.read_bytes()
   with self.assertRaises(FileExistsError):self.call(a,a)
   self.assertEqual(a.read_bytes(),before)
if __name__=='__main__':unittest.main()
