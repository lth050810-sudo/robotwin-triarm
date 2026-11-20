"""Shared RoboTwin task/robot configuration loading (no simulator imports).

The three-arm runtime uses three independent Panda bodies. Legacy dual-arm
configuration and historical data semantics remain separate.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from math import isfinite
from pathlib import Path
from typing import Any

import yaml
import xml.etree.ElementTree as ET

TASK_CONFIG_ROOT = Path(__file__).resolve().parents[1] / "env_cfg" / "task_config"


def _read_mapping(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def _base_pose(robot: Mapping[str, Any]) -> list[float]:
    pose = robot.get("base_pose")
    if not isinstance(pose, (list, tuple)) or len(pose) != 7:
        raise ValueError("base_pose must contain [x, y, z, qw, qx, qy, qz]")
    try:
        pose = [float(value) for value in pose]
    except (TypeError, ValueError) as exc:
        raise ValueError("base_pose must contain seven finite numbers") from exc
    if not all(isfinite(value) for value in pose) or sum(v * v for v in pose[3:]) < 1e-12:
        raise ValueError("base_pose must be finite with a nonzero quaternion")
    return pose


def _arm_slot(arm: Mapping[str, Any], expected_id: str, default: int) -> int:
    if not isinstance(arm, Mapping) or arm.get("id") != expected_id:
        raise ValueError(f"Expected arm ID {expected_id}")
    slot = arm.get("slot", default)
    if type(slot) is not int or slot < 0:
        raise ValueError(f"{expected_id} slot must be a nonnegative integer")
    if expected_id != "arm_2" and slot != default:
        raise ValueError(f"{expected_id} must use slot {default} in the current runtime")
    return slot


def _joint_dim(config: Mapping[str, Any], slot: int, label: str) -> int:
    # These arrays are indexed by the robot runtime, so fail before constructing it.
    for field in ("arm_joints_name", "move_group", "ee_joints", "gripper_name"):
        values = config.get(field)
        if not isinstance(values, list) or slot >= len(values):
            raise ValueError(f"{label} slot {slot} is missing from {field}")
    joints = config["arm_joints_name"][slot]
    if not isinstance(joints, list) or not joints or not all(isinstance(j, str) and j for j in joints):
        raise ValueError(f"{label} slot {slot} needs a nonempty arm_joints_name list")
    return len(joints)


def _panda_config(config, robot, robot_file, repository_root, profile):
    """Validate the physical limits and resolve planner paths without writes."""
    config = deepcopy(config)
    allowed = {'embodiment', 'gripper_scale', 'gripper_stiffness', 'gripper_damping',
               'joint_stiffness', 'joint_damping'}
    if set(profile) - allowed or profile.get('embodiment') != 'franka-panda':
        raise ValueError('Unsupported Panda robot_profile')
    config.update({k: deepcopy(v) for k, v in profile.items() if k != 'embodiment'})
    for key in ('joint_stiffness','joint_damping','gripper_stiffness','gripper_damping'):
        value=config.get(key)
        if type(value) not in (int,float) or not isfinite(value) or value<=0:
            raise ValueError('Invalid Panda drive gain: '+key)
    if config.get('dual_arm') is not False or _joint_dim(config, 0, 'Panda') != 7:
        raise ValueError('Panda must be a seven-joint single-arm body')
    names = config['arm_joints_name'][0]
    if len(set(names)) != 7:
        raise ValueError('Duplicate Panda arm joint names')
    initial = robot.get('initial_arm_qpos', config.get('homestate', [None])[0])
    if (not isinstance(initial, (list, tuple)) or len(initial) != 7
            or any(type(v) not in (int, float) or not isfinite(v) for v in initial)):
        raise ValueError('initial_arm_qpos requires seven finite joint angles')
    urdf = Path(robot_file) / config['urdf_path']
    joints = {j.get('name'): j for j in ET.parse(urdf).findall('joint')}
    scale = config.get('gripper_scale')
    if (not isinstance(scale, list) or len(scale) != 2 or scale[0] == scale[1]
            or any(type(v) not in (int, float) or not isfinite(v) for v in scale)):
        raise ValueError('Invalid Panda gripper_scale')
    gripper = config['gripper_name'][0]
    limits_to_check = [(n, float(q)) for n, q in zip(names, initial)]
    for name, multiplier, offset in [(gripper['base'], 1., 0.), *gripper['mimic']]:
        limits_to_check.extend((name, x * multiplier + offset) for x in scale)
    for name, target in limits_to_check:
        joint = joints.get(name)
        limit = None if joint is None else joint.find('limit')
        if (limit is None or not isfinite(target)
                or not float(limit.get('lower')) <= target <= float(limit.get('upper'))):
            raise ValueError(f'Initial pose/gripper target outside URDF limits: {name}')
    # Robot retains left/right slot indexing; each independent body uses its
    # own single-arm slot replicated into both legacy views.
    for field in ('arm_joints_name', 'move_group', 'ee_joints', 'gripper_name'):
        value = deepcopy(config[field][0]); config[field] = [value, deepcopy(value)]
    config['homestate'] = [list(initial), list(initial)]
    config['initial_arm_qpos'] = list(initial)
    config['robot_pose'] = [_base_pose(robot)]
    template = (Path(robot_file) / 'curobo_tmp.yml').read_text(encoding='utf-8')
    resolved = template.replace('${ASSETS_PATH}', str(repository_root))
    planner = yaml.safe_load(resolved)
    kinematics = planner['robot_cfg']['kinematics']
    for key in ('urdf_path', 'collision_spheres'):
        if not isinstance(kinematics[key], str) or not Path(kinematics[key]).is_file():
            raise ValueError(f'Unresolved Panda planner asset: {key}')
    config['curobo_config'] = planner
    # Upstream 5 mm goals are coarser than the fixed task's 3 mm maximum
    # release correction. Bind the tighter Panda-only solve into metadata.
    config['planner_precision'] = dict(position_threshold=.0001,rotation_threshold=.001)
    return config


def resolve_robot_config(
    task_args: Mapping[str, Any], *, config_root: str | Path = TASK_CONFIG_ROOT,
) -> tuple[dict[str, Any], str]:
    """Return independent, runtime-ready args and the legacy embodiment name.

    Relative embodiment paths are relative to the repository containing env_cfg,
    not the shell's working directory. Input dictionaries are never mutated.
    """
    if not isinstance(task_args, Mapping):
        raise ValueError("Task configuration must be a mapping")
    args = deepcopy(dict(task_args))
    config_root = Path(config_root).resolve()
    repository_root = config_root.parent.parent
    registry = _read_mapping(config_root / "_embodiment_config.yml")

    def load_embodiment(name):
        if not isinstance(name, str) or name not in registry:
            raise ValueError(f"Unknown embodiment: {name!r}")
        entry = registry[name]
        raw_path = entry.get("file_path") if isinstance(entry, Mapping) else None
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"Missing embodiment path: {name}")
        path = Path(raw_path)
        if not path.is_absolute():
            path = repository_root / path
        path = path.resolve()
        return str(path), _read_mapping(path / "config.yml")

    mode = args.get("robot_mode", "dual_arm")
    if mode == "tri_arm":
        if args.get("arm_order") != ["arm_0", "arm_1", "arm_2"]:
            raise ValueError("tri_arm arm_order must be [arm_0, arm_1, arm_2] in the current runtime")
        robots = args.get("robots")
        if not isinstance(robots, list) or len(robots) != 3 or not all(isinstance(r, Mapping) for r in robots):
            raise ValueError('tri_arm requires three independent Panda robot entries; old 2+1 is unsupported')
        ids = [r.get('id') for r in robots]
        if any(not isinstance(x, str) or not x.strip() for x in ids) or len(set(ids)) != 3:
            raise ValueError('Robot IDs must be unique nonempty strings')
        profile_path = args.get('robot_profile', 'env_cfg/robot_profiles/tri_panda.yml')
        profile = _read_mapping(repository_root / profile_path)
        configs, paths = [], []
        for i, robot in enumerate(robots):
            arms = robot.get('arms')
            if (not isinstance(arms, list) or len(arms) != 1 or not isinstance(arms[0], Mapping)
                    or arms[0].get('id') != f'arm_{i}' or type(arms[0].get('slot', 0)) is not int
                    or arms[0].get('slot', 0) != 0):
                raise ValueError(f'Each Panda must bind arm_{i} to its single-arm slot 0')
            if robot.get('embodiment') != 'franka-panda':
                raise ValueError('tri_arm requires franka-panda for all three robots')
            path, config = load_embodiment(robot['embodiment'])
            configs.append(_panda_config(config, robot, path, repository_root, profile))
            paths.append(path)
        dims = [7, 7, 7]
        name = args.get('embodiment_name', 'franka_panda_triarm')
        if name != 'franka_panda_triarm':
            raise ValueError('Panda tri_arm embodiment_name must be franka_panda_triarm')
        args.update(
            left_robot_file=paths[0], right_robot_file=paths[1],
            left_embodiment_config=configs[0], right_embodiment_config=configs[1],
            dual_arm_embodied=False, embodiment_dis=0., third_robot_file=paths[2],
            third_embodiment_config=configs[2], third_arm_slot=0,
            third_arm_id="arm_2", multi_robot=True,
        )
        from scripts.robot_identity import panda_metadata
        args['robot_metadata'] = panda_metadata(args, profile)
    elif mode == "dual_arm":
        embodiment = args.get("embodiment")
        if not isinstance(embodiment, list) or len(embodiment) not in (1, 3):
            raise ValueError("dual_arm embodiment must contain one item or three items")
        left_file, left_config = load_embodiment(embodiment[0])
        right_name = embodiment[0] if len(embodiment) == 1 else embodiment[1]
        right_file, right_config = load_embodiment(right_name)
        dims = [_joint_dim(left_config, 0, "left"), _joint_dim(right_config, 1, "right")]
        name = str(embodiment[0])
        if len(embodiment) == 3:
            args["embodiment_dis"] = embodiment[2]
            name += "+" + str(embodiment[1])
        args.update(
            left_robot_file=left_file, right_robot_file=right_file,
            left_embodiment_config=left_config, right_embodiment_config=right_config,
            dual_arm_embodied=len(embodiment) == 1, arm_order=["left", "right"], multi_robot=False,
        )
    else:
        raise ValueError(f"Unsupported robot_mode: {mode}")

    args.update(robot_mode=mode, embodiment_name=name, arm_joint_dims=dims)
    # RoboTwin exposes one normalized scalar gripper command per arm.
    args["joint_action_dim"] = sum(dims) + len(dims)
    return args, name


def load_task_config(
    task_name: str, task_config: str, *, config_root: str | Path = TASK_CONFIG_ROOT,
) -> tuple[dict[str, Any], str]:
    """Load task YAML, robot layout and head camera dimensions for both entry points."""
    config_root = Path(config_root)
    args = _read_mapping(config_root / f"{task_config}.yml")
    args["task_name"] = task_name
    args["task_config"] = task_config
    args, name = resolve_robot_config(args, config_root=config_root)
    cameras = _read_mapping(config_root / "_camera_config.yml")
    camera_type = args.get("camera", {}).get("head_camera_type")
    if camera_type not in cameras:
        raise ValueError(f"Unknown head_camera_type: {camera_type!r}")
    if args["camera"].get("collect_wrist_camera", True):
        wrist_type = args["camera"].get("wrist_camera_type")
        if wrist_type not in cameras:
            raise ValueError(f"Unknown wrist_camera_type: {wrist_type!r}")
    args["head_camera_h"] = cameras[camera_type]["h"]
    args["head_camera_w"] = cameras[camera_type]["w"]
    return args, name
