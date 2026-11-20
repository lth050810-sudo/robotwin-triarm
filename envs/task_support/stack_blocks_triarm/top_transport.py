"""Straight, bounded expert transport; the ordinary executor still checks collisions."""
import math
import numpy as np
import transforms3d as t3d
from envs.robot.triarm_contact_motion import _rotation_error


def coalesce_top_route(start, targets):
    """Keep lift/corners separate; only coalesce collinear horizontal waypoints."""
    previous = np.asarray(start, dtype=float)
    groups = []; direction = None
    for target in targets:
        point = np.asarray(target, dtype=float)
        if previous.shape != (3,) or point.shape != (3,) or not np.isfinite(np.r_[previous, point]).all():
            raise ValueError('Invalid top route point')
        delta = point-previous; distance = np.linalg.norm(delta)
        if not 0 < distance <= .09:
            raise ValueError('Original top route segment exceeds90mm')
        horizontal = abs(delta[2]) <= 1e-8
        unit = delta/distance
        if horizontal and direction is not None and np.linalg.norm(unit-direction) <= 1e-8:
            groups[-1].append(point.copy())
        else:
            groups.append([point.copy()])
        direction = unit if horizontal else None
        previous = point
    return groups


def plan_top_transport(task, entry, target, *, recorded_plan=None, waypoints=None):
    import sapien
    from envs.utils import ArmTag
    controller = task._triarm_contact
    if (getattr(task, 'factory_task_version', None) != 'factory-stack-v1'
            or getattr(task, '_top_transfer', False) is not True
            or getattr(task, 'factory_phase', None) not in ('top_transfer', 'top_staging')
            or getattr(task, '_policy_contact_enabled', False) or getattr(task, 'eval_mode', False)
            or entry['index'] != 2 or entry['side'] != 'third'
            or entry['entity'] is not task.block_2.actor
            or controller._entry(task.block_2.actor, 'arm_2') is not entry):
        raise ValueError('Cartesian transport requires the registered third expert scope')
    record = controller.book.record(entry['entity'])
    if record is None or record.state != 'HELD':
        raise ValueError('Cartesian transport requires actual held-object authority')
    dt = float(task.scene.get_timestep())
    if not math.isfinite(dt) or abs(dt-.004) > 1e-9:
        raise ValueError('Uncalibrated Cartesian transport timestep')
    current = np.asarray(task.get_arm_pose(ArmTag('arm_2')), dtype=float)
    target = np.asarray(target, dtype=float)
    if (current.shape != (7,) or target.shape != (7,)
            or not np.isfinite(np.r_[current, target]).all()
            or abs(np.linalg.norm(current[3:])-1) > 1e-6
            or abs(np.linalg.norm(target[3:])-1) > 1e-6):
        raise ValueError('Invalid Cartesian transport pose')
    if _rotation_error(t3d.quaternions.quat2mat(current[3:]), t3d.quaternions.quat2mat(target[3:])) > 1e-6:
        raise ValueError('Cartesian transport cannot rotate the held object')
    delta = target[:3]-current[:3]
    distance = float(np.linalg.norm(delta))
    partitions = np.array([1.])
    if waypoints is None:
        if not 0 < distance <= .09:
            raise ValueError('Cartesian transport segment exceeds90mm')
    else:
        via = np.asarray(waypoints, dtype=float)
        if (task.factory_phase != 'top_transfer' or via.ndim != 2 or via.shape[1] != 7
                or not 2 <= len(via) <= 4 or not np.isfinite(via).all()
                or not np.allclose(via[-1], target, atol=1e-8, rtol=0)
                or not np.allclose(via[:, 3:], target[3:], atol=1e-8, rtol=0)
                or np.max(abs(via[:, 2]-target[2])) > 1e-8 or abs(delta[2]) > .002
                or np.linalg.norm(delta[:2]) <= 1e-8):
            raise ValueError('Invalid continuous horizontal route')
        partitions = ((via[:, :2]-current[:2])@delta[:2])/np.dot(delta[:2], delta[:2])
        pieces = np.diff(np.r_[0., partitions])
        if (np.any(pieces <= 0) or np.any(pieces*distance > .09)
                or abs(partitions[-1]-1.) > 1e-8
                or np.max(np.linalg.norm(via[:, :2]-current[:2]-partitions[:, None]*delta[:2], axis=1)) > 1e-8):
            raise ValueError('Continuous route must retain ordered90mm collinear windows')
    mean_speed = .04 if waypoints is None else .05
    frames = int(math.ceil(max(.6, distance/mean_speed)/.004))+1
    art = entry['art']; q0 = np.asarray(art.get_qpos(), dtype=float)
    step = task._sim_step
    joints = art.get_active_joints(); names = [j.get_name() for j in joints]
    indices = [names.index(j.get_name()) for j in task.robot.third_arm_joints]
    limits = np.asarray(art.get_qlimits(), dtype=float)
    if (len(indices) != 7 or len(set(indices)) != 7 or q0.shape != (len(joints),)
            or not np.isfinite(q0).all() or limits.shape != (len(q0), 2)
            or np.isnan(limits).any() or np.any(limits[:, 0] > limits[:, 1])):
        raise ValueError('Invalid Cartesian transport native articulation')
    mask = np.zeros(len(q0), dtype=np.int32); mask[indices] = 1
    links = art.get_links()
    link_index = next(i for i, link in enumerate(links)
                      if link.get_name() == entry['anchor'].entity.get_name())
    root = np.asarray(links[0].pose.to_transformation_matrix(), dtype=float)
    anchor = np.asarray(entry['anchor'].entity.pose.to_transformation_matrix(), dtype=float)
    invroot = np.linalg.inv(root); model = art.create_pinocchio_model()
    model.compute_forward_kinematics(q0)
    if not np.allclose(root@model.get_link_pose(link_index).to_transformation_matrix(), anchor, atol=2e-6, rtol=0):
        raise ValueError('Native transport FK disagrees with measured scene')
    saved = None
    if recorded_plan is not None:
        if (not isinstance(recorded_plan, dict) or set(recorded_plan) != {'status', 'position', 'velocity'}
                or recorded_plan['status'] != 'Success'):
            raise ValueError('Invalid saved Cartesian transport plan')
        saved = np.asarray(recorded_plan['position'], dtype=float)
        saved_velocity = np.asarray(recorded_plan['velocity'], dtype=float)
        if (saved.shape != (frames, 7) or saved_velocity.shape != saved.shape
                or not np.isfinite(saved).all() or not np.isfinite(saved_velocity).all()
                or not np.allclose(saved[0], q0[indices], atol=1e-6, rtol=0)):
            raise ValueError('Saved Cartesian transport start/shape mismatch')
    rows = []; q = q0.copy(); branch_reference = q0.copy(); partition_index = 0
    for i, u in enumerate(np.linspace(0, 1, frames)):
        phase = 10*u**3-15*u**4+6*u**5
        if waypoints is not None:
            # C2 position profile: cubic velocity ramps occupy 20% at either
            # end, with constant cruise between. Peak speed is 1.25x mean,
            # instead of the full quintic's 1.875x; endpoints still have zero
            # velocity and acceleration. Geometry and sample checks are intact.
            ramp = .2; peak = 1./(1.-ramp)
            edge = min(u, 1.-u)
            if edge < ramp:
                v = edge/ramp
                part = peak*ramp*(v**3-.5*v**4)
                phase = part if u < .5 else 1.-part
            else:
                phase = peak*(u-ramp/2.)
        desired = anchor.copy(); desired[:3, 3] += phase*delta
        if saved is not None:
            q = q0.copy(); q[indices] = saved[i]; ok = True
        elif i == 0:
            ok = True
        else:
            q, ok, _ = model.compute_inverse_kinematics(
                link_index, sapien.Pose(invroot@desired), q, mask, eps=1e-7, max_iterations=200, dt=.5)
            q = np.asarray(q, dtype=float)
        if (not ok or q.shape != q0.shape or not np.isfinite(q).all()
                or not np.array_equal(q[mask == 0], q0[mask == 0])
                or np.max(abs(q[indices]-branch_reference[indices])) >= .75
                or np.any(q < limits[:, 0]-1e-7) or np.any(q > limits[:, 1]+1e-7)):
            raise ValueError('Cartesian transport IK/branch/joint-limit rejection')
        model.compute_forward_kinematics(q)
        actual = root@model.get_link_pose(link_index).to_transformation_matrix()
        if (not np.isfinite(actual).all() or np.linalg.norm(actual[:3, 3]-desired[:3, 3]) >= .00002
                or _rotation_error(actual[:3, :3], desired[:3, :3]) >= .0002):
            raise ValueError('Cartesian transport left its straight corridor')
        rows.append(q[indices].copy())
        # Check the boundary against the previous window BEFORE resetting its
        # reference; a branch jump must not be hidden at a waypoint crossing.
        if partition_index < len(partitions)-1 and phase >= partitions[partition_index]:
            branch_reference = q.copy(); partition_index += 1
    position = np.asarray(rows)
    velocity = np.gradient(position, dt, axis=0); velocity[[0, -1]] = 0.
    acceleration = np.gradient(velocity, dt, axis=0)
    if np.max(abs(velocity)) > .5 or np.max(abs(acceleration)) > 1.:
        raise ValueError('Cartesian transport exceeds expert velocity/acceleration limits')
    if saved is not None and not np.allclose(saved_velocity, velocity, atol=1e-6, rtol=0):
        raise ValueError('Saved Cartesian transport velocity mismatch')
    if task._sim_step != step or not np.array_equal(art.get_qpos(), q0):
        raise ValueError('Cartesian planning modified live physics')
    return dict(status='Success', position=position, velocity=velocity)
