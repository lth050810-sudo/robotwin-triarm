import copy,unittest
from unittest.mock import patch
from scripts import robot_config
from test_tri_panda_config import panda_config


class PandaDriveProfileTests(unittest.TestCase):
    def test_all_three_pandas_use_measured_tracking_profile(self):
        args,_=robot_config.resolve_robot_config(panda_config())
        for side in ('left','right','third'):
            c=args[side+'_embodiment_config']
            self.assertEqual((c['joint_stiffness'],c['joint_damping']),(4000,400))
            self.assertEqual((c['gripper_stiffness'],c['gripper_damping']),(1000,200))

    def test_original_dual_arm_gains_remain_unchanged(self):
        args,_=robot_config.resolve_robot_config(dict(embodiment=['franka-panda','franka-panda',.8]))
        for side in ('left','right'):
            c=args[side+'_embodiment_config']
            self.assertEqual((c['joint_stiffness'],c['joint_damping']),(1000,200))

    def test_invalid_profile_gains_are_rejected_before_runtime(self):
        read=robot_config._read_mapping
        for field in ('joint_stiffness','joint_damping','gripper_stiffness','gripper_damping'):
            for bad in (-1,0,True,float('nan')):
                def changed(path):
                    result=read(path)
                    if path.name=='tri_panda.yml':result=dict(result,**{field:bad})
                    return result
                with self.subTest(field=field,bad=bad),patch.object(robot_config,'_read_mapping',changed),self.assertRaises(ValueError):
                    robot_config.resolve_robot_config(panda_config())

if __name__=='__main__':unittest.main()
