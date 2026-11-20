"""Fixed-seed, read-only-to-production stage 6 baseline capture.

Each seed uses a fresh process and exclusive output directory. A failed expert
task is baseline data, not a passing final safety acceptance.
"""
import argparse
from contextlib import contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def pending_solver_rng_control(requested):
    result = {name: dict(requested=requested, effective=None, status='not_applied')
              for name in ('python', 'numpy', 'torch', 'mplib')}
    result['mplib'].update(passed_to_api=None, ompl_effective=None, native_warning='',
        ompl_effective_scope='global seed normalization only; existing planner RNG states unverified')
    result['curobo_internal'] = dict(effective=None, status='backend_defaults_not_controlled')
    return result


@contextmanager
def capture_native_stderr():
    """Capture the installed C++ backend's actual warning, then replay it.

    Used only in this single-threaded seed-setting portion of a test process.
    No request-value-to-effective-value inference without backend evidence.
    """
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile(mode='w+b') as stream:
        try:
            os.dup2(stream.fileno(), 2)
            yield stream
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
            stream.seek(0)
            warning = stream.read().decode('utf-8', errors='replace')
            sys.stderr.write(warning)
            stream.seek(0)


def apply_solver_rng_control(requested, record, numpy_module, torch_module, mplib_module):
    for name, setter in (('python', random.seed), ('numpy', numpy_module.random.seed),
                         ('torch', torch_module.manual_seed)):
        setter(requested)
        record[name].update(effective=requested, status='applied')
    row = record['mplib']
    row.update(passed_to_api=requested, status='applying')
    try:
        with capture_native_stderr() as captured:
            mplib_module.set_global_seed(requested)  # preserve original input/behavior
            captured.seek(0)
            warning = captured.read().decode('utf-8', errors='replace')
        row.update(native_warning=warning, status='applied_not_queryable')
        if requested == 0 and 'Random generator seed cannot be 0. Using 1 instead.' in warning:
            row['ompl_effective'] = 1
            row['ompl_evidence'] = 'observed native backend warning in this call'
    except Exception:
        row['status'] = 'failed'
        raise


def run_seed(cli):
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch
    import mplib
    from scripts.eval_policy_xpolicylab import load_task_args
    from envs.place_three_objects_tray_triarm import place_three_objects_tray_triarm

    task = place_three_objects_tray_triarm()
    args, _ = load_task_args(dict(task_name='place_three_objects_tray_triarm',
                                 task_config='triarm_clean', policy_name='stage6_baseline'))
    args.update(save_data=False, save_path=str(cli.output_dir / 'data'),
                render_freq=0, eval_video_log=False, seed=cli.seed, now_ep_num=cli.seed)
    result = dict(mode=cli.mode, seed=cli.seed, environment_seed=cli.seed,
                  setup_completed=False, solver_seed_requested=cli.solver_seed,
                  solver_rng_control=pending_solver_rng_control(cli.solver_seed),
                  initialization_rng_control=dict(numpy_torch_seed_requested=cli.seed,
                      python='not explicitly seeded by task setup',
                      mplib_curobo='existing initialization defaults; not controlled here'),
                  gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), observations=[],
                  runtime_error=None, task_success=False, baseline_capture_complete=False)
    started = time.monotonic()
    try:
        task.setup_demo(**args)
        result['setup_completed'] = True
        # setup_demo seeds NumPy/Torch using the environment seed. Reset solver
        # entry RNGs afterwards, leaving already-created scene poses unchanged.
        apply_solver_rng_control(cli.solver_seed, result['solver_rng_control'], np, torch, mplib)
        result['versions'] = {name: importlib.metadata.version(name)
                              for name in ('sapien', 'mplib', 'torch', 'numpy')}
        result['initial_objects'] = {name: getattr(task, name).get_pose().p.tolist()
                                     for name in ('bottle', 'cup', 'block')}
        original_move = task.move

        def traced_move(*groups, **kwargs):
            before = {side: len(getattr(task, side + '_joint_path'))
                      for side in ('left', 'right', 'third')}
            returned = original_move(*groups, **kwargs)
            row = dict(step=int(task._sim_step), returned=returned,
                       plan_success=bool(task.plan_success), paths={})
            for side in before:
                row['paths'][side] = [None if path is None else path.get('status')
                    for path in getattr(task, side + '_joint_path')[before[side]:]]
            result['observations'].append(row)
            print('MOVE_TRACE ' + json.dumps(row), flush=True)
            return returned

        task.move = traced_move
        task.play_once()
        result.update(task_success=bool(task.check_success()), plan_success=bool(task.plan_success),
            role_flags={name: bool(getattr(task, name))
                        for role in task._SUCCESS_ROLES for name in role[3:]},
            actual_arm_motion=dict(task.arm_motion_valid),
            stable_observation_count=int(task.stable_observation_count),
            sim_step=int(task._sim_step), sim_time=float(task._sim_time),
            final_objects={name: getattr(task, name).get_pose().p.tolist()
                           for name in ('bottle', 'cup', 'block')},
            baseline_capture_complete=True)
        result['failure_class'] = ('none' if result['task_success'] else
            'expert_planning_failure_unlocalized' if not task.plan_success else
            'task_predicate_not_satisfied')
    except Exception:
        result['runtime_error'] = traceback.format_exc()
        result['failure_class'] = 'runtime_error'
        traceback.print_exc()
    finally:
        try:
            task.close_env()
        except Exception:
            result['cleanup_error'] = traceback.format_exc()
        result['elapsed_s'] = time.monotonic() - started
        write_json(cli.output_dir / 'result.json', result)
        print('BASELINE_RESULT ' + json.dumps(result), flush=True)
    return 0 if result['baseline_capture_complete'] and not result.get('cleanup_error') else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['baseline', 'final'], required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--solver-seed', type=int, default=0)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, help=argparse.SUPPRESS)
    cli = parser.parse_args()
    if cli.mode != 'baseline':
        parser.error('Final acceptance is not implemented in task 1; cannot claim a safety pass.')
    if cli.seed is not None:
        return run_seed(cli)
    cli.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in cli.seeds:
        destination = cli.output_dir / ('seed_' + str(seed))
        destination.mkdir()
        command = [sys.executable, str(Path(__file__).resolve()), '--mode', cli.mode,
                   '--seed', str(seed), '--solver-seed', str(cli.solver_seed),
                   '--output-dir', str(destination)]
        with (destination / 'run.log').open('x') as log:
            started = time.monotonic()
            try:
                proc = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=300, check=False)
                code = proc.returncode
            except subprocess.TimeoutExpired:
                code = 124
        row = dict(seed=seed, exit_code=code, elapsed_s=time.monotonic() - started)
        rows.append(row)
        print(json.dumps(row), flush=True)
        if code != 0:
            break  # user requested pause at problems; do not silently continue
    write_json(cli.output_dir / 'summary.json', rows)
    return 0 if len(rows) == len(cli.seeds) and all(row['exit_code'] == 0 for row in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
