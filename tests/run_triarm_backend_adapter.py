"""Explicit real-backend test for sort_woodenblocks_triarm start/index adaptation.

Candidates and their raw-to-model segments are inspected, never executed.
This is not the complete T0 gate or a continuous-trajectory safety certificate.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def run(output):
    import numpy as np
    from mplib.sapien_utils import SapienPlanningWorld, SapienPlanner
    from mplib.sapien_utils.conversion import convert_object_name
    from scripts.robot_config import load_task_config
    from envs.sort_woodenblocks_triarm import sort_woodenblocks_triarm
    from run_triarm_cross_arm_collision import fingerprint
    from triarm_backend_adapter import prepare_start, plan_joint_candidate, plan_pose_candidate
    report = dict(passed=False, task='sort_woodenblocks_triarm', seed=0,
                  phase='setup', results=[], execution_authorized=False,
                  continuous_trajectory_verified=False)
    started = time.monotonic(); task = before = None
    def save():
        (output/'result.json').write_text(json.dumps(report, indent=2, allow_nan=False,
            default=lambda value: value.tolist() if isinstance(value, np.ndarray) else value.item()), encoding='utf-8')
    try:
        args, _ = load_task_config('sort_woodenblocks_triarm', 'triarm_clean')
        args.update(seed=0, now_ep_num=0, save_data=False, collect_data=False,
                    save_path=str(output/'unused'), render_freq=0, eval_video_log=False,
                    eval_mode=False, need_plan=True)
        task = sort_woodenblocks_triarm(); task.setup_demo(**args)
        before = fingerprint(task)
        (output/'live-before.json').write_text(json.dumps(before, indent=2), encoding='utf-8')
        report['phase'] = 'three_independent_views'
        planners = {}; worlds = {}
        for side in ('left', 'right', 'third'):
            world = SapienPlanningWorld(task.scene, [getattr(task.robot, side+'_entity')])
            planner = SapienPlanner(world, getattr(task.robot, side+'_move_group'))
            assert len(world.get_planned_articulations()) == 1
            planners[side] = planner; worlds[side] = world
        originals = {s: p.robot.get_qpos().copy() for s, p in planners.items()}
        all_models = {(s, convert_object_name(art)): worlds[s].get_articulation(convert_object_name(art))
                      for s in planners for art in task.scene.get_all_articulations()}
        all_q = {key: model.get_qpos().copy() for key, model in all_models.items()}
        for side, planner in planners.items():
            report['phase'] = side+'_candidates'
            entity = getattr(task.robot, side+'_entity')
            raw = entity.get_qpos().copy()
            names = [j.name for j in entity.active_joints]
            assert names == planner.robot.get_user_joint_names()
            group = [names.index(j.name) for j in getattr(task.robot, side+'_arm_joints')]
            assert group == list(planner.move_group_joint_indices)
            revolute = [i for i, joint in enumerate(entity.active_joints) if joint.type.startswith('revolute')]
            limits = planner.joint_limits.copy()
            prepared = prepare_start(raw, limits, group, revolute)
            goal = prepared['model_start'].copy()
            goal[group[-1]] += .03
            if side == 'third':
                goal[group[1]] = max(prepared['model_start'][group[1]], .001)
                if 'initial_arm_qpos' in args['third_embodiment_config']:
                    np.testing.assert_allclose(raw[group],args['third_embodiment_config']['initial_arm_qpos'],atol=.001,rtol=0)
                    assert not prepared['corrections']
                else:
                    assert raw[group[1]] < 0, 'Legacy real boundary fixture changed; inspect it'
                    assert prepared['corrections'] and prepared['requires_start_segment_validation']
            joint_result = plan_joint_candidate(planner, raw, goal, limits, group, revolute)
            planner.robot.set_qpos(goal, full=True)
            planner.pinocchio_model.compute_forward_kinematics(goal)
            pose_goal = planner.pinocchio_model.get_link_pose(planner.move_group_link_id)
            planner.robot.set_qpos(originals[side], full=True)
            pose_result = plan_pose_candidate(planner, raw, pose_goal, limits, group, revolute)
            fixed = [i for i in range(len(raw)) if i not in group]
            for kind, candidate in (('joint', joint_result), ('masked_ik', pose_result)):
                assert candidate['status'] == 'candidate' and not candidate['execution_authorized']
                np.testing.assert_array_equal(candidate['raw_start'], raw)
                np.testing.assert_array_equal(candidate['start_segment'][0], raw)
                for point in candidate['position_full']:
                    np.testing.assert_array_equal(point[fixed], raw[fixed])
                # Current SDK-filtered discrete collision queries are recorded;
                # they do not certify interval clearance or contact permissions.
                tested = 0
                try:
                    for point in np.concatenate([candidate['start_segment'], candidate['position_full']]):
                        planner.robot.set_qpos(point, full=True)
                        assert not worlds[side].check_collision(), (side, kind, 'discrete SDK collision')
                        tested += 1
                    if kind == 'masked_ik':
                        planner.pinocchio_model.compute_forward_kinematics(candidate['position_full'][-1])
                        reached = planner.pinocchio_model.get_link_pose(planner.move_group_link_id)
                        error = float(pose_goal.distance(reached))
                        assert error < 1e-3, (side, error)
                        candidate['ik_pose_error'] = error
                finally:
                    planner.robot.set_qpos(originals[side], full=True)
                candidate['sdk_discrete_states_checked'] = tested
                report['results'].append(dict(side=side, kind=kind, **candidate))
                print('CANDIDATE '+json.dumps(dict(side=side, kind=kind,
                    samples=len(candidate['position_full']), corrections=candidate['corrections'])), flush=True)
            for key, model in all_models.items():
                np.testing.assert_array_equal(model.get_qpos(), all_q[key])
            assert fingerprint(task) == before
            save()
        report['phase'] = 'real_rejection_controls'
        planner = planners['third']; raw = task.robot.third_entity.get_qpos().copy()
        group = list(planner.move_group_joint_indices)
        limits = planner.joint_limits.copy()
        # Preserve the historical boundary case explicitly after changing the
        # configured initial pose. This is a shadow input, not current feedback.
        legacy = raw.copy(); legacy[group] = 0.; legacy[group[1]] = -1.2465818377549454e-9
        legacy_goal = legacy.copy(); legacy_goal[group[1]] = .001; legacy_goal[group[-1]] = .03
        boundary = plan_joint_candidate(planner, legacy, legacy_goal, limits, group, group)
        np.testing.assert_array_equal(boundary['raw_start'],legacy)
        assert boundary['corrections'] and boundary['requires_start_segment_validation']
        assert not boundary['execution_authorized']
        report['legacy_boundary_shadow'] = boundary
        invalid = raw.copy(); invalid[1] = -1e-6
        try:
            plan_joint_candidate(planner, invalid, goal, limits, group, group)
        except ValueError as error:
            assert 'JOINT_LIMIT_VIOLATION' in str(error)
            report['larger_violation_rejected'] = True
        else:
            raise AssertionError('Larger real-start violation accepted')
        try:
            plan_joint_candidate(planner, raw, goal, limits, group, group, constraint_pose=[1, 0, 0, 0, 0, 0])
        except ValueError as error:
            assert 'UNSUPPORTED_CONSTRAINT' in str(error)
            report['constraint_not_silently_discarded'] = True
        else:
            raise AssertionError('Unsupported constraint silently accepted')
        report['passed'] = True
    except Exception:
        report['error'] = traceback.format_exc(); traceback.print_exc()
    finally:
        if before is not None:
            after = fingerprint(task)
            report['live_state_unchanged'] = before == after
            report['passed'] = report['passed'] and before == after
            (output/'live-after.json').write_text(json.dumps(after, indent=2), encoding='utf-8')
        if task is not None and hasattr(task, 'scene'):
            try: task.close_env(clear_cache=True)
            except Exception: report['cleanup_error'] = traceback.format_exc(); report['passed'] = False
        report['elapsed_s'] = time.monotonic()-started; save()
        print('RESULT '+json.dumps({k: report.get(k) for k in ('passed','phase','live_state_unchanged','elapsed_s','error')}), flush=True)
    return 0 if report['passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve(); output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(ROOT), str(ROOT/'tests')]
    sys.dont_write_bytecode = True
    import os
    os.chdir(ROOT)
    return run(output)


if __name__ == '__main__': raise SystemExit(main())
