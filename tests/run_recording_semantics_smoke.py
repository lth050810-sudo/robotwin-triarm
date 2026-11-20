"""Real simulation -> cached frames -> HDF5/video acceptance, no policy model."""
import argparse
import importlib
import json
import pickle
import sys
import tempfile
from pathlib import Path
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.collect_data import load_task_args


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['dual_arm', 'tri_arm'], required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    cli = parser.parse_args()
    tri = cli.mode == 'tri_arm'
    name = 'place_three_objects_tray_triarm' if tri else 'adjust_bottle'
    args, _ = load_task_args(name, 'triarm_clean' if tri else 'demo_clean')
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=cli.mode + '-', dir=cli.output_dir))
    args.update(seed=0, now_ep_num=0, save_data=True, save_path=str(run), render_freq=0,
                eval_mode=False, need_plan=True)
    task = getattr(importlib.import_module('envs.' + name), name)()
    print('RECORDING_START ' + str(run), flush=True)
    try:
        task.setup_demo(**args)
        initial = task.get_obs()
        camera_count = 4 if tri else 3
        assert len([x for x in initial['observation'].values() if 'rgb' in x]) >= camera_count
        sides = ['left', 'right', 'third'] if tri else ['left', 'right']
        for side in sides:
            entity = getattr(task.robot, side + '_entity')
            joints = getattr(task.robot, side + '_arm_joints')
            actual = entity.get_qpos()
            indices = [entity.get_active_joints().index(j) for j in joints]
            field = side + '_arm' if side != 'third' else 'arm_2'
            np.testing.assert_allclose(initial['joint_state'][field], actual[indices], atol=1e-7)
        task._take_picture()
        first_step = task._sim_step
        task._take_picture()
        assert task.FRAME_IDX == 1
        controls = {}
        for side in sides:
            start = np.asarray(getattr(task.robot, 'get_' + side + '_arm_jointState')()[:-1])
            goal = start.copy()
            goal[0] += .04
            controls[side + '_arm'] = dict(position=np.linspace(start, goal, 9), velocity=np.zeros((9, len(start))))
            controls[side + '_gripper'] = dict(num_step=9, per_step=-.1, result=np.linspace(1., .5, 9))
        task.take_dense_action(controls, save_freq=3)
        assert task._sim_step == first_step + 9
        # Deliberately nonuniform capture intervals are retained, not invented as 15Hz.
        for _ in range(7):
            task._step_scene()
        task._take_picture()
        files = sorted(Path(task.folder_path['cache']).glob('*.pkl'), key=lambda p: int(p.stem))
        frames = []
        for path in files:
            with path.open('rb') as file:
                frames.append(pickle.load(file))
        times = np.array([frame['recording']['sim_time'] for frame in frames])
        steps = np.array([frame['recording']['sim_step'] for frame in frames])
        assert np.all(np.diff(steps) > 0)
        np.testing.assert_allclose(np.diff(times), np.diff(steps) * task.scene.get_timestep(), atol=1e-10)
        differences = [float(np.max(np.abs(f['joint_state']['vector'] - f['control_target']['vector']))) for f in frames]
        assert max(differences) > .001, 'Fixture must actually distinguish command from measured feedback'
        task.merge_pkl_to_hdf5_video(instructions=['recording semantics smoke'])
        path = Path(task.save_dir) / 'data/episode_0000000.hdf5'
        with h5py.File(path) as handle:
            assert handle.attrs['measured_state_available']
            assert handle.attrs['timing_available']
            np.testing.assert_allclose(handle['timing/state_time'], times[:-1])
            np.testing.assert_allclose(handle['timing/action_time'], times[1:])
            for side in sides:
                field = side + '_arm' if side != 'third' else 'arm_2'
                np.testing.assert_allclose(handle['state/' + field + '_joint_states'], [f['joint_state'][field] for f in frames[:-1]], atol=1e-6)
                np.testing.assert_allclose(handle['action/' + field + '_joint_states'], [f['control_target'][field] for f in frames[1:]], atol=1e-6)
            assert len(handle['vision/cam_head/colors']) == len(frames) - 1
            frequency = float(handle['additional_info/frequency'][()])
            assert not handle['timing'].attrs['uniform']
        videos = list(Path(task.save_dir).rglob('*.mp4'))
        assert len(videos) >= camera_count and all(p.stat().st_size > 0 for p in videos)
        result = dict(mode=cli.mode, passed=True, frames=len(frames), pairs=len(frames)-1,
                      steps=steps.tolist(), times=times.tolist(), frequency=frequency,
                      max_state_target_difference=max(differences), videos=len(videos), hdf5=str(path))
        (cli.output_dir / (cli.mode + '.json')).write_text(json.dumps(result, indent=2))
        print('RECORDING_SMOKE_PASS ' + json.dumps(result), flush=True)
    finally:
        if hasattr(task, 'scene'):
            task.close_env(clear_cache=True)


if __name__ == '__main__':
    main()
