import copy,gzip,json,pickle,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from test_panda_collection_dense import data
from test_panda_collection_contract import fixture
from envs.task_support.stack_blocks_triarm.collection_artifacts import exclusive_json,exclusive_gzip_json,file_manifest
from envs.task_support.stack_blocks_triarm import collection_validation as v


class DatasetBindingTests(unittest.TestCase):
    def setup_bundle(self,root):
        args,cache=fixture();args['now_ep_num']=0
        (root/'_traj_data').mkdir();(root/'_traj_data/episode0.pkl').write_bytes(pickle.dumps(cache))
        (root/'data').mkdir();hdf=root/'data/episode_0000000.hdf5';hdf.write_bytes(b'fixture')
        (root/'instruction').mkdir();(root/'instruction/episode_0000000.json').write_text('{}')
        (root/'scene_info.json').write_text('{}')
        raw=root/'.cache/episode0';raw.mkdir(parents=True)
        for i in range(2):(raw/(str(i)+'.pkl')).write_bytes(b'raw')
        for phase in ('planning','replay'):
            d=root/'panda-evidence'/phase;d.mkdir(parents=True)
            value=data();value.update(robot_metadata=args['robot_metadata'],phase=phase,
                source_contract_sha256=cache['panda_stack_v1']['sha256'] if phase=='replay' else None)
            exclusive_gzip_json(d/'commands.json.gz',value)
            exclusive_json(d/'phase-manifest.json',dict(completed=True,phase=phase,post_expert_steps=250,
                source_contract_sha256=value['source_contract_sha256'],artifacts=file_manifest(d,['commands.json.gz'])))
        return args,hdf,raw

    def run_validation(self,root,args,hdf,raw):
        with patch.object(v,'validate_raw_samples',return_value={'raw_frames':2}),patch.object(v,'_validate_panda_hdf',return_value={'transitions':1}),patch.object(v,'_validate_panda_language',return_value={'seen':4}):
            return v.validate_panda_episode(root,args,hdf,raw)

    def test_bundle_binds_both_phases_raw_cache_and_dataset_without_absolute_paths(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);args,hdf,raw=self.setup_bundle(root)
            result=self.run_validation(root,args,hdf,raw)
            self.assertTrue(result['passed']);saved=json.loads((root/'panda-data-manifest.json').read_text())
            self.assertIn('_traj_data/episode0.pkl',saved['artifacts'])
            self.assertIn('.cache/episode0/0.pkl',saved['artifacts'])
            self.assertNotIn(str(root),json.dumps(saved))
            with self.assertRaises(FileExistsError):self.run_validation(root,args,hdf,raw)

    def test_corrupt_bundle_or_wrong_replay_identity_cannot_publish(self):
        for mode in ('corrupt','identity','lineage','incomplete'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as t:
                root=Path(t);args,hdf,raw=self.setup_bundle(root);d=root/'panda-evidence/replay'
                if mode=='corrupt':(d/'commands.json.gz').write_bytes(b'changed')
                else:
                    with gzip.open(d/'commands.json.gz','rt') as f:value=json.load(f)
                    if mode=='identity':value['robot_metadata']['joint_action_dim']=21
                    elif mode=='lineage':value['source_contract_sha256']='wrong'
                    else:value['completed']=False
                    with gzip.open(d/'commands.json.gz','wt') as f:json.dump(value,f)
                    m=json.loads((d/'phase-manifest.json').read_text());m['artifacts']=file_manifest(d,['commands.json.gz'])
                    (d/'phase-manifest.json').write_text(json.dumps(m))
                with self.assertRaises(ValueError):self.run_validation(root,args,hdf,raw)
                self.assertFalse((root/'panda-data-manifest.json').exists())

if __name__=='__main__':unittest.main()
