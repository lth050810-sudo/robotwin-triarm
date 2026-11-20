"""Real-scene, fixed-pose cross-arm collision regression (explicit GPU entry).

This characterizes the current SAPIEN -> MPLib/FCL boundary. It does not enable
a production safety guard or certify continuous trajectories, attachments, or
all T0 capabilities. No pose is applied to the live simulation after setup.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
SIDES = ('left', 'right', 'third')


def fingerprint(task):
    from sapien.physx import PhysxRigidDynamicComponent
    bodies = [dict(name=art.name, qpos=art.get_qpos().tolist(),
                   qvel=art.get_qvel().tolist(), root=art.root_pose.to_transformation_matrix().tolist(),
                   targets=[j.get_drive_target().tolist() for j in art.active_joints],
                   velocity_targets=[j.get_drive_velocity_target().tolist() for j in art.active_joints])
              for art in task.scene.get_all_articulations()]
    actors = []
    for entity in task.scene.get_all_actors():
        body = entity.find_component_by_type(PhysxRigidDynamicComponent)
        actors.append(dict(name=entity.name, id=entity.per_scene_id,
                           pose=entity.pose.to_transformation_matrix().tolist(),
                           velocity=None if body is None else body.linear_velocity.tolist(),
                           angular_velocity=None if body is None else body.angular_velocity.tolist()))
    return dict(bodies=bodies, actors=actors, step=int(task._sim_step),
                time=float(task._sim_time), attempts=int(task.take_action_cnt))


def convex_overlap_margin(first, second):
    """Independent LP oracle: a ball strictly inside both convex solids.

Uses transformed vertices/halfspaces, not FCL's collision/distance result.
Unsupported oracle geometry fails rather than assuming an expected collision.
"""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull
    from mplib.collision_detection.fcl import Box, Convex
    best = -1.
    for a, b in itertools.product(first.shapes, second.shapes):
        inequalities = []
        for shape in (a, b):
            geometry = shape.get_collision_geometry()
            if isinstance(geometry, Box):
                vertices = np.asarray(list(itertools.product((-1., 1.), repeat=3))) * geometry.side / 2
            elif isinstance(geometry, Convex):
                vertices = np.asarray(geometry.get_vertices())
            else:
                raise TypeError('Independent overlap oracle does not support '+type(geometry).__name__)
            transform = shape.get_pose().to_transformation_matrix()
            world_vertices = vertices @ transform[:3, :3].T + transform[:3, 3]
            inequalities.extend(ConvexHull(world_vertices).equations)
        inequalities = np.asarray(inequalities)
        solution = linprog([0., 0., 0., -1.],
                           A_ub=np.c_[inequalities[:, :3], np.ones(len(inequalities))],
                           b_ub=-inequalities[:, 3],
                           bounds=[(None, None)]*3+[(0., None)], method='highs')
        if solution.success:
            best = max(best, float(solution.x[3]))
    return best


def run(output_dir):
    import numpy as np
    from mplib import Pose
    from mplib.collision_detection.fcl import Box, CollisionObject, collide, distance
    from mplib.sapien_utils import SapienPlanningWorld
    from mplib.sapien_utils.conversion import convert_object_name
    from scripts.robot_config import load_task_config
    from envs.sort_woodenblocks_triarm import sort_woodenblocks_triarm

    fixture_path = Path(__file__).with_name('fixtures')/'triarm_cross_arm_cases.json'
    fixture = json.loads(fixture_path.read_text(encoding='utf-8'))
    report = dict(passed=False, scope='fixed shadow geometry only', phase='fixture',
                  fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  cases=[], initial_pairs={}, seed=fixture['seed'], continuous_safety_certified=False)
    started = time.monotonic()
    task = before = None
    def save():
        (output_dir/'result.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    try:
        assert fixture['version'] == 1
        assert fixture['task'] == 'sort_woodenblocks_triarm' and fixture['task_config'] == 'triarm_clean'
        assert fixture['seed'] == 0
        assert fixture['clearance_m'] == .005
        expected_pairs = set(itertools.combinations(SIDES, 2))
        assert len(fixture['cases']) == 3 and {tuple(c['arms']) for c in fixture['cases']} == expected_pairs
        args, _ = load_task_config(fixture['task'], fixture['task_config'])
        args.update(seed=fixture['seed'], now_ep_num=0, save_data=False, collect_data=False,
                    save_path=str(output_dir/'unused'), render_freq=0, eval_video_log=False,
                    eval_mode=False, need_plan=True)
        report['phase'] = 'setup'
        print('PHASE setup', flush=True)
        task = sort_woodenblocks_triarm()
        task.setup_demo(**args)
        before = fingerprint(task)
        (output_dir/'live-before.json').write_text(json.dumps(before, indent=2), encoding='utf-8')
        report['phase'] = 'world_and_fk'
        world = SapienPlanningWorld(task.scene, [task.robot.left_entity])
        entities = {s: getattr(task.robot, s+'_entity') for s in SIDES}
        models = {s: world.get_articulation(convert_object_name(entities[s])) for s in SIDES}
        initial = {s: models[s].get_qpos().copy() for s in SIDES}
        groups, mappings = {}, {}
        def objects(s):
            return {o.name: o for o in models[s].get_fcl_model().get_collision_objects()}
        def reset():
            for s in SIDES:
                models[s].set_qpos(initial[s], full=True)
        maximum_error = 0.
        for s in SIDES:
            np.testing.assert_allclose(models[s].get_base_pose().to_transformation_matrix(),
                                       fixture['base_poses'][s], atol=1e-5, rtol=0)
            active = [j.name for j in entities[s].active_joints]
            assert active == models[s].get_user_joint_names()
            joints = getattr(task.robot, s+'_arm_joints')
            mappings[s] = {j.name: active.index(j.name) for j in joints}
            names = {joints[0].child_link.name}
            while True:
                expanded = names | {j.child_link.name for j in entities[s].joints
                                    if j.parent_link is not None and j.parent_link.name in names}
                if expanded == names:
                    break
                names = expanded
            obj = objects(s)
            groups[s] = sorted(names & obj.keys())
            assert groups[s]
            for link in entities[s].links:
                if not link.collision_shapes:
                    continue
                direct = SapienPlanningWorld.convert_physx_component(link)
                shadow = obj[link.name]
                assert len(shadow.shapes) == len(link.collision_shapes)
                poses = [(shadow.pose, direct.pose)] + [(a.get_pose(), b.get_pose())
                                                       for a, b in zip(shadow.shapes, direct.shapes)]
                for a, b in poses:
                    error = float(np.max(np.abs(a.to_transformation_matrix()-b.to_transformation_matrix())))
                    assert error <= 1e-5, (s, link.name, error)
                    maximum_error = max(maximum_error, error)
        assert set(groups['left']).isdisjoint(groups['right'])
        report.update(max_pose_matrix_error=maximum_error, collision_link_groups=groups,
                      joint_mapping=mappings)

        def check_pair(a, b):
            first, second = objects(a), objects(b)
            closest = dict(distance_m=float('inf'), links=None)
            hits = []
            for na, nb in itertools.product(groups[a], groups[b]):
                hit = bool(collide(first[na], second[nb]).is_collision())
                # 0 is only an intersection sentinel, not penetration depth.
                d = 0. if hit else float(distance(first[na], second[nb]).min_distance)
                assert np.isfinite(d) and d >= 0, (na, nb, d)
                if hit:
                    hits.append([na, nb])
                if d < closest['distance_m']:
                    closest = dict(distance_m=d, links=[na, nb])
            return dict(closest=closest, collisions=hits,
                        checked_link_pairs=len(groups[a])*len(groups[b]))

        report['phase'] = 'distance_boundary'
        box = CollisionObject(Box(.1, .1, .1), Pose())
        report['distance_checks'] = []
        for center, want, safe in ((.15, .05, True), (.104, .004, False), (.106, .006, True)):
            other = CollisionObject(Box(.1, .1, .1), Pose(p=[center, 0, 0], q=[1, 0, 0, 0]))
            actual = float(distance(box, other).min_distance)
            assert abs(actual-want) <= 1e-5
            assert (actual >= .005) == safe
            report['distance_checks'].append(dict(expected_m=want, actual_m=actual, margin_safe=safe))
        assert collide(box, CollisionObject(Box(.1, .1, .1), Pose(p=[.05, 0, 0], q=[1, 0, 0, 0]))).is_collision()
        report['phase'] = 'initial_pairs'
        for a, b in itertools.combinations(SIDES, 2):
            row = check_pair(a, b)
            assert not row['collisions'] and row['closest']['distance_m'] >= .005, row
            report['initial_pairs'][a+'_'+b] = row
        save()

        report['phase'] = 'fixed_counterexamples'
        # Both orders verify reset independence without random search or IK.
        for order, cases in (('forward', fixture['cases']), ('reverse', fixture['cases'][::-1])):
            for case in cases:
                reset()
                a, b = case['arms']
                assert set(case['joint_targets']) == {a, b}
                allowed = {s: set() for s in SIDES}
                for s in (a, b):
                    targets = case['joint_targets'][s]
                    assert set(targets) == set(mappings[s])
                    q = models[s].get_qpos().copy()
                    for joint in getattr(task.robot, s+'_arm_joints'):
                        value = targets[joint.name]
                        lo, hi = np.asarray(joint.get_limits())[0]
                        assert np.isfinite(value) and lo <= value <= hi, (s, joint.name, value)
                        q[mappings[s][joint.name]] = value
                    models[s].set_qpos(q, full=True)
                    for other in SIDES:
                        if entities[other] is entities[s]:
                            allowed[other].update(mappings[s].values())
                for s in SIDES:
                    fixed = [i for i in range(len(initial[s])) if i not in allowed[s]]
                    np.testing.assert_array_equal(models[s].get_qpos()[fixed], initial[s][fixed])
                la, lb = case['expected_links']
                assert la in groups[a] and lb in groups[b]
                oa, ob = objects(a)[la], objects(b)[lb]
                margin = convex_overlap_margin(oa, ob)
                assert margin > 1e-5, ('Fixture does not establish independent overlap', case['id'], margin)
                assert collide(oa, ob).is_collision(), ('Known overlapping links missed', case['id'], la, lb)
                result = check_pair(a, b)
                assert [la, lb] in result['collisions']
                reset()
                restored = check_pair(a, b)
                assert not restored['collisions'] and restored['closest']['distance_m'] >= .005
                assert fingerprint(task) == before, 'Query mutated live scene'
                report['cases'].append(dict(id=case['id'], order=order,
                    independent_overlap_radius_m=margin, collision=result,
                    restored=restored, unrequested_joints_unchanged=True))
                save()
                print('PASS '+order+' '+case['id'], flush=True)
        report['passed'] = True
    except Exception:
        report['error'] = traceback.format_exc()
        traceback.print_exc()
    finally:
        if before is not None:
            after = fingerprint(task)
            report['live_state_unchanged'] = before == after
            report['passed'] = report['passed'] and before == after
            (output_dir/'live-after.json').write_text(json.dumps(after, indent=2), encoding='utf-8')
        if task is not None and hasattr(task, 'scene'):
            try:
                task.close_env(clear_cache=True)
            except Exception:
                report['cleanup_error'] = traceback.format_exc()
                report['passed'] = False
        report['elapsed_s'] = time.monotonic()-started
        save()
        print('RESULT '+json.dumps({k: report.get(k) for k in
              ('passed', 'phase', 'live_state_unchanged', 'elapsed_s', 'error')}), flush=True)
    return 0 if report['passed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    # Asset/config paths in the current simulator are relative to the repository.
    import os
    os.chdir(ROOT)
    return run(output)


if __name__ == '__main__':
    raise SystemExit(main())
