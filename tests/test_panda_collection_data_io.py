import copy,json,pickle,tempfile,unittest
from pathlib import Path
import h5py,numpy as np
from test_panda_collection_dense import data
from test_panda_collection_contract import fixture
from envs.task_support.stack_blocks_triarm.collection_validation import _validate_panda_hdf,validate_raw_samples


class DatasetIOTests(unittest.TestCase):
    def test_real_hdf5_metadata_timing_and_semantics_are_checked(self):
        args,_=fixture();value=data();meta=args['robot_metadata']
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'data.hdf5'
            with h5py.File(path,'w') as f:
                f.attrs['robot_metadata']=json.dumps(meta);f.attrs['recording_schema_version']=2
                f.create_group('state').attrs['semantics']='measured'
                action=f.create_group('action');action.attrs['joint_semantics']='next_sampled_drive_target';action.attrs['not_full_control_sequence']=True
                timing=f.create_group('timing');timing['dt']=[.008]
                for name,sample in zip(('state','action'),value['samples']):
                    timing[name+'_sim_step']=[sample['step']];timing[name+'_time']=[sample['time']]
            self.assertEqual(_validate_panda_hdf(path,meta,value['samples'])['joint_action_dim'],24)
            with h5py.File(path,'a') as f:f['timing/action_time'][0]+=.001
            with self.assertRaises(ValueError):_validate_panda_hdf(path,meta,value['samples'])
            with h5py.File(path,'a') as f:
                f['timing/action_time'][0]=.048;f['action'].attrs['not_full_control_sequence']=False
            with self.assertRaises(ValueError):_validate_panda_hdf(path,meta,value['samples'])

    def test_real_raw_frames_match_measured_and_target_samples(self):
        args,_=fixture();value=data();meta=args['robot_metadata']
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for i,sample in enumerate(value['samples']):
                frame=dict(recording=dict(schema_version=2,sim_step=sample['step'],sim_time=sample['time'],robot_metadata_json=json.dumps(meta)),
                           joint_state=sample['measured'],control_target=sample['targets'])
                (root/(str(i)+'.pkl')).write_bytes(pickle.dumps(frame))
            self.assertTrue(validate_raw_samples(root,value,meta)['dense_sample_pairing'])
            frame['joint_state']['vector'][0]+=1
            (root/'1.pkl').write_bytes(pickle.dumps(frame))
            with self.assertRaises(ValueError):validate_raw_samples(root,copy.deepcopy(data()),meta)

if __name__=='__main__':unittest.main()
