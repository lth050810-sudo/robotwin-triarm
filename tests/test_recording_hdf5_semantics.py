import copy
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs.utils.pkl2hdf5 import create_xpolicylab_hdf5, pkl_files_to_hdf5_and_video


def fixture(tri=True, legacy=False):
    names = ['left_arm', 'right_arm'] + (['arm_2'] if tri else [])
    measured, targets, requested, poses = {}, {}, {}, {}
    for name in names:
        grip = name.replace('_arm', '_gripper') if name != 'arm_2' else 'arm_2_gripper'
        measured[name] = np.repeat(np.array([1., 2., 3.])[:, None], 6, axis=1)
        targets[name] = np.repeat(np.array([10., 20., 30.])[:, None], 6, axis=1)
        requested[name] = np.repeat(np.array([100., 200., 300.])[:, None], 6, axis=1)
        measured[grip] = np.array([.2, .3, .4])
        targets[grip] = np.array([.7, .8, .9])
        requested[grip] = np.array([0., 0., 0.])
        ee = name.replace('_arm', '_endpose') if name != 'arm_2' else 'arm_2_endpose'
        poses[ee] = np.array([[i, 0., 0., 1., 0., 0., 0.] for i in (1., 2., 3.)])
    data = dict(joint_action=requested, endpose=copy.deepcopy(poses), observation={
        'head_camera': {'rgb': np.zeros((3, 4, 4, 3), dtype=np.uint8)}})
    if not legacy:
        data.update(joint_state=measured, control_target=targets, ee_state=poses,
                    recording=dict(schema_version=[2, 2, 2], sim_step=[0, 5, 15],
                                   sim_time=[0., .02, .06], physics_dt=[.004] * 3))
    return data


def to_frame(data, index):
    return {key: to_frame(value, index) if isinstance(value, dict) else value[index]
            for key, value in data.items()}


class RecordingHdf5SemanticsTest(unittest.TestCase):
    def test_state_uses_actual_feedback_action_uses_next_applied_not_requested_target(self):
        for tri in (False, True):
            with self.subTest(tri=tri), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'episode.hdf5'
                self.assertEqual(create_xpolicylab_hdf5(fixture(tri), path, [], 15), 2)
                with h5py.File(path) as handle:
                    for arm in (['left_arm', 'right_arm', 'arm_2'] if tri else ['left_arm', 'right_arm']):
                        np.testing.assert_allclose(handle['state/' + arm + '_joint_states'][:, 0], [1., 2.])
                        np.testing.assert_allclose(handle['action/' + arm + '_joint_states'][:, 0], [20., 30.])
                    np.testing.assert_allclose(handle['state/left_ee_joint_states'][:, 0], [.2, .3])
                    np.testing.assert_allclose(handle['action/left_ee_joint_states'][:, 0], [.8, .9])

    def test_real_future_pose_is_labeled_as_measurement_not_command(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'episode.hdf5'
            create_xpolicylab_hdf5(fixture(), path, [], 15)
            with h5py.File(path) as handle:
                self.assertIn('next_state', handle)
                np.testing.assert_allclose(handle['next_state/arm_2_ee_poses'][:, 0], [2., 3.])
                self.assertEqual(handle['action/arm_2_ee_poses'].attrs['semantics'], 'next_measured_pose_not_command')
                self.assertEqual(handle['action/arm_2_ee_poses'].id, handle['next_state/arm_2_ee_poses'].id)

    def test_timing_preserves_nonuniform_intervals_and_derives_nominal_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'episode.hdf5'
            create_xpolicylab_hdf5(fixture(), path, [], 15)
            with h5py.File(path) as handle:
                self.assertIn('timing', handle)
                np.testing.assert_allclose(handle['timing/state_time'], [0., .02])
                np.testing.assert_allclose(handle['timing/action_time'], [.02, .06])
                np.testing.assert_allclose(handle['timing/dt'], [.02, .04])
                np.testing.assert_array_equal(handle['timing/state_sim_step'], [0, 5])
                np.testing.assert_array_equal(handle['timing/action_sim_step'], [5, 15])
                self.assertAlmostEqual(float(handle['additional_info/frequency'][()]), 100 / 3)
                self.assertFalse(handle['timing'].attrs['uniform'])

    def test_legacy_conversion_retains_numeric_values_without_fabricating_real_state_or_time(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'legacy.hdf5'
            create_xpolicylab_hdf5(fixture(legacy=True), path, [], 15)
            with h5py.File(path) as handle:
                np.testing.assert_allclose(handle['state/left_arm_joint_states'][:, 0], [100., 200.])
                np.testing.assert_allclose(handle['action/left_arm_joint_states'][:, 0], [200., 300.])
                self.assertEqual(handle['state'].attrs.get('semantics'), 'legacy_command_proxy')
                self.assertFalse(handle.attrs['measured_state_available'])
                self.assertFalse(handle.attrs['timing_available'])
                self.assertNotIn('timing', handle)
                self.assertEqual(handle['additional_info/frequency'][()], 15)

    def test_invalid_new_records_are_rejected_before_creating_output(self):
        changes = [
            lambda d: d.pop('joint_state'),
            lambda d: d['joint_state'].pop('arm_2'),
            lambda d: d['control_target'].__setitem__('left_arm', np.zeros((2, 6))),
            lambda d: d['recording'].__setitem__('sim_time', [0., 0., .06]),
            lambda d: d['recording'].__setitem__('sim_step', [0, 5, 4]),
            lambda d: d['recording'].__setitem__('sim_step', [0, 5.5, 15]),
            lambda d: d['recording'].__setitem__('schema_version', [2, 1, 2]),
            lambda d: d['joint_state'].__setitem__('left_gripper', [0., np.nan, 0.]),
            lambda d: d['observation']['head_camera'].__setitem__('rgb', np.zeros((2, 4, 4, 3), dtype=np.uint8)),
        ]
        for index, change in enumerate(changes):
            with self.subTest(case=index), tempfile.TemporaryDirectory() as directory:
                data = fixture()
                change(data)
                path = Path(directory) / 'invalid.hdf5'
                with self.assertRaises(ValueError):
                    create_xpolicylab_hdf5(data, path, [], 15)
                self.assertFalse(path.exists())

    def test_converter_never_overwrites_an_existing_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'existing.hdf5'
            path.write_bytes(b'historical-data')
            with self.assertRaises(FileExistsError):
                create_xpolicylab_hdf5(fixture(), path, [], 15)
            self.assertEqual(path.read_bytes(), b'historical-data')

    def test_partial_ee_state_is_rejected_but_disabled_poses_are_allowed(self):
        with tempfile.TemporaryDirectory() as directory:
            data = fixture()
            del data['ee_state']['right_endpose']
            path = Path(directory) / 'out.hdf5'
            with self.assertRaises(ValueError):
                create_xpolicylab_hdf5(data, path, [], 15)
            self.assertFalse(path.exists())
            data.pop('endpose')
            data.pop('ee_state')
            create_xpolicylab_hdf5(data, path, [], 15)
            with h5py.File(path) as handle:
                self.assertNotIn('left_ee_poses', handle['state'])

    def test_malformed_present_modalities_are_rejected_before_output(self):
        changes = [
            lambda d: d.pop('observation'),
            lambda d: d['observation']['head_camera'].__setitem__('rgb', np.zeros((3, 4, 4, 4), dtype=np.uint8)),
            lambda d: d['observation']['head_camera'].__setitem__('depth', np.zeros((3, 2, 2))),
            lambda d: d['observation']['head_camera'].__setitem__('intrinsic_cv', np.zeros((3, 2, 3))),
            lambda d: d['observation']['head_camera'].__setitem__('cam2world_gl', np.zeros((3, 2, 4))),
            lambda d: (d['joint_action'].pop('arm_2'), d['control_target'].pop('arm_2')),
        ]
        for index, change in enumerate(changes):
            with self.subTest(case=index), tempfile.TemporaryDirectory() as directory:
                data = fixture()
                change(data)
                path = Path(directory) / 'invalid.hdf5'
                with self.assertRaises(ValueError):
                    create_xpolicylab_hdf5(data, path, [], 15)
                self.assertFalse(path.exists())

    def test_failed_encoding_does_not_leave_final_or_temporary_hdf5(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'out.hdf5'
            with patch('envs.utils.pkl2hdf5.images_encoding', side_effect=RuntimeError('encoder failed')):
                with self.assertRaises(RuntimeError):
                    create_xpolicylab_hdf5(fixture(), path, [], 15)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_existing_later_camera_video_prevents_all_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            data = fixture()
            data['observation']['right_camera'] = copy.deepcopy(data['observation']['head_camera'])
            files = []
            for index in range(3):
                path = Path(directory) / f'{index}.pkl'
                with path.open('wb') as file:
                    pickle.dump(to_frame(data, index), file)
                files.append(path)
            existing = Path(directory) / 'out_right_wrist.mp4'
            existing.write_bytes(b'historical-video')
            with patch('envs.utils.pkl2hdf5.images_to_video') as encoder:
                with self.assertRaises(FileExistsError):
                    pkl_files_to_hdf5_and_video(files, Path(directory) / 'out.hdf5', str(Path(directory) / 'out.mp4'))
                encoder.assert_not_called()
            self.assertEqual(existing.read_bytes(), b'historical-video')
            self.assertFalse((Path(directory) / 'out_head.mp4').exists())
            self.assertFalse((Path(directory) / 'out.hdf5').exists())

    def test_mixed_legacy_and_new_cache_is_rejected_before_video_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            files = []
            for index, legacy in enumerate((False, True, False)):
                path = Path(directory) / f'{index}.pkl'
                with path.open('wb') as file:
                    pickle.dump(to_frame(fixture(legacy=legacy), index), file)
                files.append(path)
            with patch('envs.utils.pkl2hdf5.images_to_video') as encoder:
                with self.assertRaises(ValueError):
                    pkl_files_to_hdf5_and_video(files, Path(directory) / 'out.hdf5', str(Path(directory) / 'out.mp4'))
                encoder.assert_not_called()

    def test_video_preview_uses_measured_nominal_rate_not_default_thirty(self):
        with tempfile.TemporaryDirectory() as directory:
            files = []
            for index in range(3):
                path = Path(directory) / f'{index}.pkl'
                with path.open('wb') as file:
                    pickle.dump(to_frame(fixture(), index), file)
                files.append(path)
            def fake_encode(frames, *, out_path, fps):
                Path(out_path).write_bytes(b'encoded-preview')
            with patch('envs.utils.pkl2hdf5.images_to_video', side_effect=fake_encode) as encoder:
                pkl_files_to_hdf5_and_video(files, Path(directory) / 'out.hdf5', str(Path(directory) / 'out.mp4'))
                self.assertAlmostEqual(encoder.call_args.kwargs.get('fps', 30.), 100 / 3)


if __name__ == '__main__':
    unittest.main()
