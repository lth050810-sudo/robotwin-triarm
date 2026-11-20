"""Fresh-process, setup-only acceptance for the tray sampling repair.

Does not execute the expert, move objects, change seeds or modify constraints.
Validates proposed poses before actor creation; records settled poses separately.
"""
import argparse
import importlib
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def run_seed(cli):
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from scripts.eval_policy_xpolicylab import load_task_args
    module = importlib.import_module('envs.place_three_objects_tray_triarm')
    task = module.place_three_objects_tray_triarm()
    args, _ = load_task_args(dict(task_name='place_three_objects_tray_triarm',
                                 task_config='triarm_clean', policy_name='sampling_acceptance'))
    args.update(seed=cli.seed, now_ep_num=cli.seed, save_data=False,
                save_path=str(cli.output_dir / 'data'), render_freq=0, eval_video_log=False)
    result = dict(environment_seed=cli.seed, setup_completed=False,
                  expert_executed=False, solver_seed_setting='not requested: setup only',
                  gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), tray_candidates=[],
                  pose_draw_count=0, error=None)
    original_sample = task._sample_actor_layout
    original_rand = module.rand_pose

    def observed_rand(**kw):
        pose = original_rand(**kw)
        result['pose_draw_count'] += 1
        if kw.get('rotate_rand'):
            result['tray_candidates'].append(dict(p=pose.p.tolist(), q=pose.q.tolist()))
        return pose

    def observed_sample(*a, **kw):
        state = np.random.get_state()
        result['layout_rng_state'] = [state[0], state[1].tolist(), int(state[2]), int(state[3]), float(state[4])]
        poses = original_sample(*a, **kw)
        result['sampled_poses'] = {name: dict(p=p.p.tolist(), q=p.q.tolist()) for name, p in poses.items()}
        # Independent original bounds and radii, not values read from sampler.
        bounds = {'tray': ((-.015, .015), (-.035, -.005)),
                  'bottle': ((-.29, -.21), (-.15, -.04)),
                  'cup': ((.21, .29), (-.15, -.04)),
                  'block': ((-.055, .055), (.19, .27))}
        radii = dict(tray=.19, bottle=np.hypot(.03382, .03433),
                     cup=np.hypot(.04321, .04345), block=np.hypot(.01894, .07535))
        for name, (xs, ys) in bounds.items():
            p = poses[name].p
            assert xs[0] - 1e-8 <= p[0] <= xs[1] + 1e-8, (name, p, xs)
            assert ys[0] - 1e-8 <= p[1] <= ys[1] + 1e-8, (name, p, ys)
        result['pairs'] = []
        for a, b in combinations(bounds, 2):
            distance = float(np.linalg.norm(poses[a].p[:2] - poses[b].p[:2]))
            required = float(radii[a] + radii[b] + .025)
            result['pairs'].append(dict(objects=[a, b], distance_m=distance,
                                        required_m=required, surplus_m=distance-required))
            assert distance > required, (a, b, distance, required)
        result['layout_validated_before_creation'] = True
        return poses

    module.rand_pose = observed_rand
    task._sample_actor_layout = observed_sample
    started = time.monotonic()
    try:
        task.setup_demo(**args)
        result['setup_completed'] = True
        result['settled_poses'] = {n: dict(p=getattr(task, n).get_pose().p.tolist(),
                                          q=getattr(task, n).get_pose().q.tolist())
                                   for n in ('tray', 'bottle', 'cup', 'block')}
        result['sim_step'] = int(task._sim_step)
    except Exception:
        result['error'] = traceback.format_exc()
        traceback.print_exc()
    finally:
        module.rand_pose = original_rand
        task._sample_actor_layout = original_sample
        try:
            task.close_env()
        except Exception:
            result['cleanup_error'] = traceback.format_exc()
        result['elapsed_s'] = time.monotonic() - started
        result['passed'] = bool(result['setup_completed'] and result.get('layout_validated_before_creation')
                                and not result['error'] and not result.get('cleanup_error'))
        write_json(cli.output_dir / 'result.json', result)
        print('INITIALIZATION_RESULT ' + json.dumps({k: result[k] for k in
            ('environment_seed', 'setup_completed', 'passed', 'elapsed_s')}), flush=True)
    return 0 if result['passed'] else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--seed', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--output-dir', type=Path, required=True)
    cli = parser.parse_args()
    if cli.seed is not None:
        return run_seed(cli)
    cli.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in cli.seeds:
        target = cli.output_dir / ('seed_' + str(seed))
        target.mkdir()
        command = [sys.executable, str(Path(__file__).resolve()), '--seed', str(seed),
                   '--output-dir', str(target)]
        with (target / 'run.log').open('x') as log:
            try:
                code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=180, check=False).returncode
            except subprocess.TimeoutExpired:
                code = 124
        rows.append(dict(seed=seed, exit_code=code))
        print(json.dumps(rows[-1]), flush=True)
        if code:
            break
    write_json(cli.output_dir / 'summary.json', rows)
    return 0 if len(rows) == len(cli.seeds) and all(r['exit_code'] == 0 for r in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
