import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
import h5py
from scripts.robot_config import resolve_robot_config
from scripts.collection_contract import replay_arguments
from test_tri_panda_config import panda_config
from test_recording_hdf5_semantics import fixture
from envs.utils.pkl2hdf5 import create_xpolicylab_hdf5
from test_triarm_policy_control import make_task,Joint


class PandaDataTests(unittest.TestCase):
    def args(self):return resolve_robot_config(panda_config())[0]

    def test_resolver_identifies_model_joint_order_and_assets(self):
        meta=self.args().get('robot_metadata',{})
        self.assertEqual(meta.get('embodiment'),'franka_panda_triarm')
        self.assertEqual(meta.get('arm_joint_dims'),[7,7,7])
        self.assertEqual(meta.get('joint_names'),[[f'panda_joint{i}' for i in range(1,8)]]*3)
        self.assertEqual(len(meta.get('config_sha256','')),64)
        self.assertTrue(meta.get('asset_sha256'))

    def test_unidentified_or_foreign_cache_cannot_execute_on_panda(self):
        args=self.args()
        cache={s+'_joint_path':[] for s in ('left','right','third')}
        for marker in (None,{'embodiment':'aloha_agilex_piper_triarm'}):
            if marker is not None:cache['robot_metadata']=marker
            with self.subTest(marker=marker),self.assertRaises(ValueError):replay_arguments(args,cache)

    def data(self):
        data=fixture();meta=self.args().get('robot_metadata',{})
        for group in ('joint_action','joint_state','control_target'):
            for i,key in enumerate(('left_arm','right_arm','arm_2')):
                data[group][key]=np.c_[data[group][key],np.full(3,70.+i)]
        data['recording']['robot_metadata_json']=[json.dumps(meta).encode()]*3
        return data,meta

    def test_hdf5_keeps_model_identity_seventh_joints_and_time_semantics(self):
        data,meta=self.data()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'new.hdf5';create_xpolicylab_hdf5(data,path,[],15)
            with h5py.File(path) as h:
                self.assertEqual(json.loads(h.attrs.get('robot_metadata','{}')),meta)
                self.assertEqual(h['state/arm_2_joint_states'].shape,(2,7))
                np.testing.assert_array_equal(h['state/arm_2_joint_states'][:,-1],[72.,72.])
                self.assertEqual(h['action/arm_2_ee_poses'].attrs['semantics'],'next_measured_pose_not_command')
                np.testing.assert_allclose(h['timing/dt'],[.02,.04])

    def test_mixed_model_metadata_rejected_before_output(self):
        data,_=self.data();data['recording']['robot_metadata_json'][1]=b'{}'
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'invalid.hdf5'
            with self.assertRaises(ValueError):create_xpolicylab_hdf5(data,p,[],15)
            self.assertFalse(p.exists())

    def test_24_qpos_routes_seventh_joint_and_gripper_without_guessing_ee(self):
        task=make_task()
        for side in ('left','right','third'):
            setattr(task.robot,side+'_arm_joints',[Joint() for _ in range(7)])
            setattr(task.robot,'get_'+side+'_arm_real_jointState',lambda:[0.]*7+[1.])
        action=np.concatenate([np.r_[np.arange(7)*.01+i*.1,.2+i*.2] for i in range(3)])
        self.assertTrue(task.take_action(action,'qpos'))
        self.assertFalse(task.robot.ee_calls)
        for i,tag in enumerate(('left','right','arm_2')):
            q=[q for a,q,v in task.robot.commands if a==tag][-1]
            np.testing.assert_allclose(q,action[i*8:i*8+7])
            self.assertAlmostEqual([v for a,v in task.robot.grippers if a==tag][-1],action[i*8+7])
        before=len(task.robot.commands)
        with self.assertRaises(ValueError):task.take_action(np.zeros(21),'qpos')
        self.assertEqual(len(task.robot.commands),before)

if __name__=='__main__':unittest.main()
