import copy,types,unittest
import numpy as np
from scripts.collection_contract import replay_arguments,verify_replay_consumed

def cache():
 return {side+'_joint_path':[dict(status='Success',position=np.zeros((2,6)),velocity=np.zeros((2,6)))] for side in ('left','right','third')}
class ReplayTest(unittest.TestCase):
 def test_three_paths_transferred_with_no_aliases(self):
  original=cache();args=dict(robot_mode='tri_arm',arm_joint_dims=[6,6,6],need_plan=True)
  result=replay_arguments(args,original)
  self.assertFalse(result['need_plan']);self.assertTrue(args['need_plan'])
  for side in ('left','right','third'):
   result[side+'_joint_path'][0]['position'][0,0]=1
   self.assertEqual(original[side+'_joint_path'][0]['position'][0,0],0)
 def test_legacy_dual_does_not_require_third(self):
  data=cache();data.pop('third_joint_path')
  out=replay_arguments(dict(robot_mode='dual_arm',arm_joint_dims=[6,6]),data)
  self.assertNotIn('third_joint_path',out)
 def test_missing_path_is_rejected(self):
  for side in ('left','right','third'):
   d=cache();d.pop(side+'_joint_path')
   with self.subTest(side=side),self.assertRaises(ValueError):replay_arguments(dict(robot_mode='tri_arm',arm_joint_dims=[6,6,6]),d)
 def test_malformed_plans_rejected(self):
  changes=[lambda d:d.update(status='Failed'),lambda d:d.update(position=np.zeros((2,5))),lambda d:d.update(velocity=np.zeros((1,6))),lambda d:d['position'].__setitem__((0,0),np.nan),lambda d:d.update(position=[]),lambda d:d.update(update_mask=[False,False])]
  for change in changes:
   d=cache();change(d['third_joint_path'][0])
   with self.subTest(change=change),self.assertRaises(ValueError):replay_arguments(dict(robot_mode='tri_arm',arm_joint_dims=[6,6,6]),d)
 def test_empty_unused_arm_paths_allowed(self):
  d=cache();d['third_joint_path']=[]
  self.assertEqual(replay_arguments(dict(robot_mode='tri_arm',arm_joint_dims=[6,6,6]),d)['third_joint_path'],[])
 def test_consumption_all_arms_and_no_leftovers(self):
  task=types.SimpleNamespace(robot_mode='tri_arm',need_plan=False,**cache(),left_cnt=1,right_cnt=1,third_cnt=1)
  verify_replay_consumed(task)
  for n in (0,2,-1):
   task.third_cnt=n
   with self.subTest(n=n),self.assertRaises(ValueError):verify_replay_consumed(task)
 def test_consumption_rejects_planning_instead_of_replay(self):
  with self.assertRaises(ValueError):verify_replay_consumed(types.SimpleNamespace(need_plan=True))
if __name__=='__main__':unittest.main()
