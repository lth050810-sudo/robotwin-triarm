"""Real startup and settled-state checks; not a rollout or continuous certificate."""
import argparse
import importlib.util
import itertools
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]
import numpy as np
from scripts.robot_config import load_task_config
from envs.sort_woodenblocks_triarm import sort_woodenblocks_triarm
from mplib.sapien_utils import SapienPlanningWorld
from mplib.sapien_utils.conversion import convert_object_name
from sapien.physx import PhysxRigidBaseComponent
from run_triarm_cross_arm_collision import fingerprint
spec = importlib.util.spec_from_file_location('startup_engineering', ROOT/'envs/robot/triarm_engineering.py')
eng = importlib.util.module_from_spec(spec); spec.loader.exec_module(eng)


def check_scene(task):
    before = fingerprint(task); started = time.monotonic()
    def remaining():
        left = 15. - (time.monotonic() - started)
        if left <= 0: raise TimeoutError('Startup scene check budget exhausted')
        return left
    world = SapienPlanningWorld(task.scene, [task.robot.left_entity])
    objects = {}; groups = {}; art_keys = {}
    for art in task.scene.get_all_articulations():
        key = convert_object_name(art); model = world.get_articulation(key)
        for obj in model.get_fcl_model().get_collision_objects():
            objects[key+'/'+obj.name] = obj; art_keys[key+'/'+obj.name] = key
    for side in ('left', 'right', 'third'):
        art = getattr(task.robot, side+'_entity'); key = convert_object_name(art)
        names = {getattr(task.robot, side+'_arm_joints')[0].child_link.name}
        while True:
            more = names | {j.child_link.name for j in art.joints if j.parent_link is not None and j.parent_link.name in names}
            if more == names: break
            names = more
        groups[side] = sorted(key+'/'+n for n in names if key+'/'+n in objects)
    pairs = []
    for a, b in itertools.combinations(('left', 'right', 'third'), 2):
        pairs.extend(itertools.product(groups[a], groups[b]))
    art = task.robot.third_entity; key = convert_object_name(art)
    adjacent = {frozenset((key+'/'+j.parent_link.name, key+'/'+j.child_link.name)) for j in art.joints if j.parent_link is not None}
    pairs.extend(p for p in itertools.combinations(sorted(k for k in objects if art_keys[k] == key), 2) if frozenset(p) not in adjacent)
    actors = []
    for actor in task.scene.get_all_actors():
        body = actor.find_component_by_type(PhysxRigidBaseComponent)
        if body is None or not body.collision_shapes: continue
        key = convert_object_name(actor); actors.append(key)
        objects[key] = SapienPlanningWorld.convert_physx_component(body)
    pairs.extend(itertools.product(sorted(set(sum(groups.values(), []))), sorted(actors)))
    probe = eng.FclSampleWorld(objects, pairs, remaining)
    answer = probe.check(objects, remaining); remaining()
    assert fingerprint(task) == before, 'Scene check mutated live state'
    return dict(pair_count=len(pairs), answer=answer, elapsed_s=time.monotonic()-started, live_state_unchanged=True)


def run(seed, output):
    report = dict(task='sort_woodenblocks_triarm', seed=seed, setup_seed=seed, episode_index=0,
                  passed=False, phase='before_first_physics', continuous_certified=False, full_task_executed=False)
    trace = []; task = None
    class Observed(sort_woodenblocks_triarm):
        def _step_scene(self):
            if not trace:
                names = [j.name for j in self.robot.third_entity.active_joints]
                self.finger_indices = [names.index(j.name) for j, _, _ in self.robot.third_gripper]
                self.arm_indices = [names.index(j.name) for j in self.robot.third_arm_joints]
                trace.append(self.robot.third_entity.get_qpos().tolist())
                report['first_qpos'] = trace[0]
                report['first_targets'] = [float(j.get_drive_target()[0]) for j, _, _ in self.robot.third_gripper]
                report['first_velocity_targets'] = [float(j.get_drive_velocity_target()[0]) for j, _, _ in self.robot.third_gripper]
                report['first_cached_gripper'] = self.robot.third_gripper_val
                assert self._sim_step == 0
                # Independent literal expectations for triarm_clean's two Piper fingers.
                np.testing.assert_allclose(np.array(trace[0])[self.finger_indices], [.04, .04], atol=1e-7, rtol=0)
                np.testing.assert_allclose(report['first_targets'], [.04, .04], atol=1e-7, rtol=0)
                np.testing.assert_array_equal(report['first_velocity_targets'], [0., 0.])
                assert report['first_cached_gripper'] == 1.
                report['startup'] = check_scene(self)
                assert not report['startup']['answer']['collisions'], report['startup']
                report['phase'] = 'setup_and_hold'
            super()._step_scene()
            trace.append(self.robot.third_entity.get_qpos().tolist())
    try:
        args, _ = load_task_config('sort_woodenblocks_triarm', 'triarm_clean')
        args.update(seed=seed, now_ep_num=0, save_data=False, collect_data=False, save_path=str(output/'unused'),
                    render_freq=0, eval_video_log=False, eval_mode=False, need_plan=True)
        task = Observed(); task.setup_demo(**args)
        report['setup_steps'] = task._sim_step
        for _ in range(int(np.ceil(.5/task.scene.get_timestep()))): task._step_scene()
        q = np.array(trace)
        assert np.isfinite(q).all()
        arm = np.array(args['third_embodiment_config']['initial_arm_qpos'])
        np.testing.assert_allclose(q[0, task.arm_indices], arm, atol=1e-7, rtol=0)
        report['max_arm_deviation_rad'] = float(np.max(np.abs(q[:, task.arm_indices]-arm)))
        report['max_gripper_deviation_m'] = float(np.max(np.abs(q[:, task.finger_indices]-.04)))
        assert report['max_arm_deviation_rad'] < .001
        assert report['max_gripper_deviation_m'] < .001
        np.testing.assert_allclose([j.get_drive_target()[0] for j, _, _ in task.robot.third_gripper], [.04, .04], atol=1e-7, rtol=0)
        report['phase'] = 'settled_scene'
        report['settled'] = check_scene(task)
        assert not report['settled']['answer']['collisions'], report['settled']
        report['recorded_states'] = len(trace)
        report['passed'] = True
    except Exception:
        report['error'] = traceback.format_exc(); traceback.print_exc()
    finally:
        if task is not None and hasattr(task, 'scene'): task.close_env(clear_cache=True)
        (output/'trace.json').write_text(json.dumps(trace))
        (output/'result.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output-dir', type=Path, required=True); args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    os.chdir(ROOT)
    raise SystemExit(run(args.seed, args.output_dir))
