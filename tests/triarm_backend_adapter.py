"""Backend probe adaptation, not imported by production control paths.

Model-input normalization permits candidate generation only. The caller must
validate the recorded raw-to-model segment and the entire trajectory before any
future execution integration. This module never grants execution permission.
"""
import numpy as np

MAX_BOUNDARY_ADJUSTMENT_RAD = 1e-8


def _indices(dimension, values, allow_empty=False):
    values = list(values)
    if (not allow_empty and not values) or any(
            isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
            or not 0 <= i < dimension for i in values) or len(set(values)) != len(values):
        raise ValueError('Invalid joint index mapping')
    return [int(i) for i in values]


def _readonly(value):
    result = np.array(value, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def prepare_start(qpos, limits, group_indices, revolute_indices):
    raw = np.array(qpos, dtype=float, copy=True)
    bounds = np.array(limits, dtype=float, copy=True)
    if raw.ndim != 1 or bounds.shape != (len(raw), 2) or not np.isfinite(raw).all() or not np.isfinite(bounds).all():
        raise ValueError('Malformed or non-finite state/limits')
    if np.any(bounds[:, 0] > bounds[:, 1]):
        raise ValueError('Inverted joint limits')
    group = _indices(len(raw), group_indices)
    revolute = _indices(len(raw), revolute_indices, allow_empty=True)
    model = raw.copy()
    corrections = []
    for index, (value, (lo, hi)) in enumerate(zip(raw, bounds)):
        if lo <= value <= hi:
            continue
        boundary = lo if value < lo else hi
        delta = boundary-value
        if index not in group or index not in revolute or abs(delta) > MAX_BOUNDARY_ADJUSTMENT_RAD:
            raise ValueError(f'JOINT_LIMIT_VIOLATION index={index} value={value} delta={delta}')
        model[index] = boundary
        corrections.append(dict(joint_index=index, raw=float(value), model=float(boundary), delta=float(delta)))
    return dict(raw_start=_readonly(raw), model_start=_readonly(model),
                start_segment=_readonly(np.stack([raw, model])), corrections=corrections,
                requires_start_segment_validation=bool(corrections),
                requires_trajectory_validation=True, execution_authorized=False)


def planning_fixed_indices(full_dimension, group_indices):
    """Excluded full-state joints are not indices in the reduced native space."""
    if not isinstance(full_dimension, (int, np.integer)) or full_dimension <= 0:
        raise ValueError('Invalid full dimension')
    _indices(full_dimension, group_indices)
    return []


def _contract(planner, qpos, limits, group_indices, revolute_indices, constraint_pose, planning_time, time_step):
    if constraint_pose is not None:
        raise ValueError('UNSUPPORTED_CONSTRAINT: probe adapter must not discard constraint_pose')
    if not np.isfinite([planning_time, time_step]).all() or planning_time <= 0 or time_step <= 0:
        raise ValueError('Invalid planning budget/time step')
    prepared = prepare_start(qpos, limits, group_indices, revolute_indices)
    group = _indices(len(prepared['raw_start']), group_indices)
    if list(planner.move_group_joint_indices) != group:
        raise ValueError('Planner move group does not match requested arm')
    return prepared, group


def plan_joint_candidate(planner, qpos, goal, limits, group_indices, revolute_indices,
                         *, constraint_pose=None, planning_time=2., time_step=.004):
    prepared, group = _contract(planner, qpos, limits, group_indices, revolute_indices,
                                constraint_pose, planning_time, time_step)
    raw, model = prepared['raw_start'], prepared['model_start']
    goal = np.array(goal, dtype=float, copy=True)
    bounds = np.asarray(limits, dtype=float)
    fixed = [i for i in range(len(raw)) if i not in group]
    if goal.shape != raw.shape or not np.isfinite(goal).all():
        raise ValueError('Malformed/non-finite goal')
    if np.any(goal < bounds[:, 0]) or np.any(goal > bounds[:, 1]):
        raise ValueError('Goal outside limits; goals are never normalized')
    if not np.array_equal(goal[fixed], raw[fixed]):
        raise ValueError('Goal changes an unrequested joint')
    snapshot = planner.robot.get_qpos().copy()
    try:
        planner.robot.set_qpos(model.copy(), full=True)
        answer = planner.plan_qpos([goal.copy()], model.copy(),
            fixed_joint_indices=planning_fixed_indices(len(raw), group), fix_joint_limits=False,
            planning_time=planning_time, time_step=time_step)
        if not np.array_equal(planner.robot.get_qpos()[fixed], model[fixed]):
            raise ValueError('Backend changed an unrequested joint')
        if answer.get('status') != 'Success':
            raise ValueError('BACKEND_REJECTED: '+str(answer.get('status')))
        positions = np.asarray(answer['position'], dtype=float)
        velocity = np.asarray(answer['velocity'], dtype=float)
        times = np.asarray(answer['time'], dtype=float)
        if (positions.ndim != 2 or positions.shape[1] != len(group) or len(positions) < 2
                or velocity.shape != positions.shape or times.shape != (len(positions),)
                or not all(np.isfinite(x).all() for x in (positions, velocity, times))
                or times[0] != 0 or not np.all(np.diff(times) > 0)):
            raise ValueError('Malformed backend trajectory')
        if not np.allclose(positions[0], model[group], atol=1e-10, rtol=0):
            raise ValueError('Backend changed the model start')
        if not np.allclose(positions[-1], goal[group], atol=1e-8, rtol=0):
            raise ValueError('Backend changed the goal')
        full = np.tile(model, (len(positions), 1)); full[:, group] = positions
        if np.any(full < bounds[:, 0]) or np.any(full > bounds[:, 1]):
            raise ValueError('Backend path violates joint limits')
        return dict(prepared, backend_status='Success', status='candidate',
                    position_full=_readonly(full), position_group=_readonly(positions),
                    velocity_group=_readonly(velocity), time=_readonly(times))
    finally:
        planner.robot.set_qpos(snapshot, full=True)


def plan_pose_candidate(planner, qpos, goal_in_base, limits, group_indices, revolute_indices,
                        *, constraint_pose=None, planning_time=2., time_step=.004):
    """Goal is explicitly in the planner's base frame, as required by its IK."""
    prepared, group = _contract(planner, qpos, limits, group_indices, revolute_indices,
                                constraint_pose, planning_time, time_step)
    model = prepared['model_start']
    fixed = [i for i in range(len(model)) if i not in group]
    mask = np.ones(len(model), dtype=bool); mask[group] = False
    snapshot = planner.robot.get_qpos().copy()
    try:
        planner.robot.set_qpos(model.copy(), full=True)
        status, goal = planner.IK(goal_in_base, model.copy(), mask,
                                  n_init_qpos=1, return_closest=True)
        if status != 'Success' or goal is None:
            raise ValueError('IK_REJECTED: '+str(status))
        goal = np.asarray(goal, dtype=float)
        if goal.shape != model.shape or not np.isfinite(goal).all():
            raise ValueError('Malformed IK result')
        # The installed wrapper angle-wraps even masked entries of its returned
        # vector. Accept only double arithmetic roundoff in that *unused output*,
        # then discard it; never command a changed non-group joint.
        delta = goal[fixed]-model[fixed]
        roundoff_bound = 32*np.finfo(np.float64).eps*np.maximum(1., np.abs(model[fixed]))
        if np.any(np.abs(delta) > roundoff_bound):
            raise ValueError('IK changed an unrequested joint')
        discarded = [dict(joint_index=i, returned=float(goal[i]), retained=float(model[i]),
                           delta=float(goal[i]-model[i])) for i in fixed if goal[i] != model[i]]
        goal = goal.copy()
        goal[fixed] = model[fixed]
        if not np.array_equal(planner.robot.get_qpos()[fixed], model[fixed]):
            raise ValueError('IK mutated an unrequested joint')
    finally:
        planner.robot.set_qpos(snapshot, full=True)
    result = plan_joint_candidate(planner, qpos, goal, limits, group, revolute_indices,
                                  constraint_pose=constraint_pose, planning_time=planning_time, time_step=time_step)
    result['ik_discarded_fixed_roundoff'] = discarded
    return result
