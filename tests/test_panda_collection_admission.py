import pickle,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
from scripts.collection_contract import replay_arguments
from scripts.collection_pipeline import _phase
from scripts.robot_identity import MESH_FILES


def arguments(directory):
    meta=dict(version=2,embodiment='franka_panda_triarm',arm_ids=['arm_0','arm_1','arm_2'],
        arm_joint_dims=[7,7,7],joint_names=[[f'panda_joint{i}' for i in range(1,8)]]*3,
        joint_action_dim=24,joint_action_type='qpos',ee_state_semantics='measured_pose_not_command',
        config_sha256='a'*64,asset_sha256={n:'b'*64 for n in MESH_FILES|{'panda.urdf','panda.srdf','collision_franka.yml','curobo_tmp.yml','config.yml'}})
    args=dict(task_name='stack_blocks_triarm',task_config='stack_blocks_triarm_collect',robot_mode='tri_arm',
        embodiment_name='franka_panda_triarm',robot_metadata=meta,arm_joint_dims=[7,7,7],seed=0,now_ep_num=0,
        panda_stack_collection_v1=True,fixed_seed_collection_v1=True,save_path=str(directory),save_freq=15,need_plan=False)
    plan=dict(status='Success',position=[[0.]*7,[.1]*7],velocity=[[0.]*7]*2)
    cache={s+'_joint_path':[plan] for s in ('left','right','third')};cache['robot_metadata']=meta
    return args,cache


class PandaAdmissionTests(unittest.TestCase):
    def test_old_path_only_panda_cache_is_rejected(self):
        args,cache=arguments('/unused')
        with self.assertRaises(ValueError):replay_arguments(args,cache)

    def test_bad_cache_is_rejected_before_new_physics_or_stale_scene_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            args,cache=arguments(d);directory=Path(d)/'_traj_data';directory.mkdir()
            with (directory/'episode0.pkl').open('xb') as f:pickle.dump(cache,f)
            task=NS(setup_demo=Mock(side_effect=AssertionError('physics should not initialize')),close_env=Mock())
            row={}
            with self.assertRaises(ValueError):_phase(task,args,row,True)
            task.setup_demo.assert_not_called();task.close_env.assert_not_called()
            self.assertFalse(row['passed'])

if __name__=='__main__':unittest.main()
