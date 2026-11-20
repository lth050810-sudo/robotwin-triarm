"""Observe the unchanged task's real sampler; never resample or move objects."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import time
import traceback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, required=True)
    cli = parser.parse_args()
    cli.output_dir.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import numpy as np
    from scripts.eval_policy_xpolicylab import load_task_args
    module = importlib.import_module('envs.place_three_objects_tray_triarm')
    task = module.place_three_objects_tray_triarm()
    args, _ = load_task_args(dict(task_name='place_three_objects_tray_triarm',
                                 task_config='triarm_clean', policy_name='stage6_sampling_diagnostic'))
    args.update(seed=cli.seed, now_ep_num=cli.seed, save_data=False,
                save_path=str(cli.output_dir / 'data'), render_freq=0, eval_video_log=False)
    result = dict(seed=cli.seed, success=False, samplers=[], tray=None,
                  observation_only=True, expert_executed=False)
    active = None
    original_rand = module.rand_pose
    original_sampler = task._create_reachable_actor

    def observed_rand(*positional, **kwargs):
        pose = original_rand(*positional, **kwargs)  # exactly one original call
        if active is None:
            result['tray'] = dict(p=pose.p.tolist(), q=pose.q.tolist())
        else:
            distances = [float(np.linalg.norm(pose.p[:2] - center))
                         for center, _ in active['occupied_raw']]
            margins = [d - t for d, t in zip(distances, active['thresholds'])]
            active['candidates'].append(dict(index=len(active['candidates']) + 1,
                position=pose.p.tolist(), distances=distances, margins=margins,
                rejected_by=[i for i, margin in enumerate(margins) if margin <= 0]))
        return pose

    def observed_sampler(name, xlim, ylim, occupied, max_attempts=50):
        nonlocal active
        radius = float(np.linalg.norm(task.ASSET_SPECS[name]['footprint_half_extents']))
        centers = [(np.asarray(center).copy(), float(r)) for center, r in occupied]
        thresholds = [radius + r + 0.025 for _, r in centers]
        corners = np.array([[x, y] for x in xlim for y in ylim])
        # Norm is convex: the maximum over this rectangle is attained at a
        # corner. If even the farthest corner fails one obstacle, all points fail.
        corner_max = [float(np.max(np.linalg.norm(corners - center, axis=1)))
                      for center, _ in centers]
        row = dict(name=name, xlim=xlim, ylim=ylim, max_attempts=max_attempts,
                   radius=radius, occupied=[dict(center=c.tolist(), radius=r) for c, r in centers],
                   occupied_raw=centers, thresholds=thresholds,
                   corners=corners.tolist(), farthest_corner_distances=corner_max,
                   impossible_against=[i for i, (d, t) in enumerate(zip(corner_max, thresholds)) if d <= t],
                   candidates=[])
        result['samplers'].append(row)
        active = row
        try:
            actor = original_sampler(name, xlim, ylim, occupied, max_attempts=max_attempts)
            row['accepted'] = True
            return actor
        except Exception:
            row['accepted'] = False
            raise
        finally:
            row.pop('occupied_raw')
            active = None

    module.rand_pose = observed_rand
    task._create_reachable_actor = observed_sampler
    started = time.monotonic()
    try:
        task.setup_demo(**args)
        result['success'] = True
    except Exception:
        result['error'] = traceback.format_exc()
        traceback.print_exc()
    finally:
        module.rand_pose = original_rand
        task._create_reachable_actor = original_sampler
        task.close_env()
        result['elapsed_s'] = time.monotonic() - started
        with (cli.output_dir / 'sampling.json').open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        print('SAMPLING_RESULT ' + json.dumps(dict(seed=cli.seed, success=result['success'],
            samplers=[dict(name=r['name'], attempts=len(r['candidates']), accepted=r['accepted'],
                           impossible_against=r['impossible_against']) for r in result['samplers']])), flush=True)
    return 0 if result['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
