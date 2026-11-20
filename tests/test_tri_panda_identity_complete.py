import copy
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scripts.robot_config import resolve_robot_config
from scripts.robot_identity import panda_metadata, validate_metadata
from scripts.collection_contract import replay_arguments
from test_tri_panda_config import panda_config
import test_tri_panda_data as panda_data
from envs.utils.pkl2hdf5 import _recording_info

PROFILE=dict(embodiment='franka-panda',gripper_scale=[0.,.04],gripper_stiffness=1000,gripper_damping=200)


class PandaCompleteIdentityTests(unittest.TestCase):
    def test_effective_arm_parameters_change_identity_and_reject_old_cache(self):
        args=resolve_robot_config(panda_config())[0]
        original=panda_metadata(args,PROFILE)
        cache=dict(robot_metadata=original,**{s+'_joint_path':[] for s in ('left','right','third')})
        for side in ('left','right','third'):
            for field,value in [('joint_stiffness',1123),('gripper_bias',.081),('delta_matrix',np.eye(3).tolist())]:
                modified=copy.deepcopy(args);modified[side+'_embodiment_config'][field]=value
                modified['robot_metadata']=panda_metadata(modified,PROFILE)
                with self.subTest(side=side,field=field):
                    self.assertNotEqual(original,modified['robot_metadata'])
                    with self.assertRaises(ValueError):replay_arguments(modified,cache)

    def test_referenced_collision_mesh_change_is_detected(self):
        args=resolve_robot_config(panda_config())[0];original=panda_metadata(args,PROFILE)
        read=Path.read_bytes
        def changed(path):
            data=read(path)
            return data+b'changed' if path.as_posix().endswith('/collision/link1.stl') else data
        with patch.object(Path,'read_bytes',changed):altered=panda_metadata(args,PROFILE)
        self.assertNotEqual(original,altered)

    def test_original_metadata_remains_readable_but_not_replayable(self):
        args=resolve_robot_config(panda_config())[0];current=args['robot_metadata']
        old=copy.deepcopy(current);old['version']=1
        old['asset_sha256']={n:old['asset_sha256'][n] for n in ('panda.urdf','panda.srdf','collision_franka.yml','curobo_tmp.yml')}
        self.assertEqual(validate_metadata(old),old)
        cache=dict(robot_metadata=old,**{s+'_joint_path':[] for s in ('left','right','third')})
        with self.assertRaises(ValueError):replay_arguments(args,cache)

    def test_panda_recording_rejects_nonscalar_grippers(self):
        for width in (0,2):
            data,_=panda_data.PandaDataTests().data()
            for group in ('joint_action','joint_state','control_target'):
                for key in ('left_gripper','right_gripper','arm_2_gripper'):
                    data[group][key]=np.zeros((3,width))
            with self.subTest(width=width),self.assertRaises(ValueError):_recording_info(data,15)

    def test_incomplete_mesh_identity_rejected(self):
        meta=resolve_robot_config(panda_config())[0]['robot_metadata']
        meta['asset_sha256'].pop('franka_description/meshes/collision/hand.stl',None)
        with self.assertRaises(ValueError):validate_metadata(meta)

if __name__=='__main__':unittest.main()
