import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.place_three_objects_tray_triarm import place_three_objects_tray_triarm


def load_args(seed, save_data=False):
    config_dir = ROOT / "env_cfg" / "task_config"
    args = yaml.safe_load((config_dir / "triarm_clean.yml").read_text(encoding="utf-8"))
    registry = yaml.safe_load(
        (config_dir / "_embodiment_config.yml").read_text(encoding="utf-8")
    )
    main_robot, third_robot = args["robots"]
    main_file = registry[main_robot["embodiment"]]["file_path"]
    third_file = registry[third_robot["embodiment"]]["file_path"]
    main_config = yaml.safe_load(
        Path(main_file, "config.yml").read_text(encoding="utf-8")
    )
    third_config = yaml.safe_load(
        Path(third_file, "config.yml").read_text(encoding="utf-8")
    )
    main_config["robot_pose"] = [main_robot["base_pose"]]
    third_config["robot_pose"] = [third_robot["base_pose"]]
    args.update(
        {
            "task_name": "place_three_objects_tray_triarm",
            "task_config": "triarm_clean",
            "left_robot_file": main_file,
            "right_robot_file": main_file,
            "left_embodiment_config": main_config,
            "right_embodiment_config": main_config,
            "dual_arm_embodied": True,
            "third_robot_file": third_file,
            "third_embodiment_config": third_config,
            "third_arm_slot": int(third_robot["arms"][0].get("slot", 0)),
            "third_arm_id": third_robot["arms"][0]["id"],
            "multi_robot": True,
            "need_plan": True,
            "save_data": save_data,
            "now_ep_num": seed,
            "seed": seed,
        }
    )
    args["save_path"] = os.path.join(
        "/mnt/pfs/pfs-yc2F4O/guangxian/wam/robotwin_data",
        "triarm_acceptance",
        f"seed_{seed}",
    )
    return args


def path_is_finite_and_nonzero(path):
    arrays = [
        np.asarray(item["position"], dtype=float)
        for item in path
        if item is not None
        and item.get("status") == "Success"
        and len(item.get("position", []))
    ]
    if not arrays:
        return False
    values = np.vstack(arrays)
    return bool(np.isfinite(values).all() and np.max(np.ptp(values, axis=0)) > 1e-3)


def _install_trace(task):
    original_move = task.move

    def traced_move(*groups, **kwargs):
        before = {
            "arm_0": len(task.left_joint_path),
            "arm_1": len(task.right_joint_path),
            "arm_2": len(task.third_joint_path),
        }
        requested = []
        for group in groups:
            if group is None:
                continue
            arm_tag, actions = group
            requested.append(
                {
                    "arm": str(getattr(arm_tag, "canonical", arm_tag)),
                    "actions": [
                        {
                            "type": action.action,
                            "target_pose": action.target_pose,
                        }
                        for action in actions
                    ],
                }
            )
        result = original_move(*groups, **kwargs)
        paths = {
            "arm_0": task.left_joint_path,
            "arm_1": task.right_joint_path,
            "arm_2": task.third_joint_path,
        }
        new_results = {
            arm: [
                None if entry is None else entry.get("status")
                for entry in path[before[arm] :]
            ]
            for arm, path in paths.items()
        }
        print(
            "TRIARM_TRACE="
            + json.dumps(
                {
                    "requested": requested,
                    "new_results": new_results,
                    "plan_success": bool(task.plan_success),
                    "move_return": result,
                },
                default=lambda value: np.asarray(value).tolist(),
                sort_keys=True,
            )
        )
        return result

    task.move = traced_move


def run_seed(seed, save_data=False, trace=False, probe_piper_home=False):
    task = place_three_objects_tray_triarm()
    args = load_args(seed, save_data=save_data)
    try:
        task.setup_demo(**args)
        if probe_piper_home:
            reported_pose = task.robot.get_third_ee_pose()
            wrapped = task.robot.third_plan_path(reported_pose)
            direct = task.robot.third_planner.plan_path(
                task.robot.third_entity.get_qpos(),
                task.robot.third_ee.global_pose,
                arms_tag="arm_2",
            )
            print(
                "PIPER_HOME_PROBE="
                + json.dumps(
                    {
                        "reported_pose": reported_pose,
                        "link_pose": task.robot.third_ee.global_pose.p.tolist()
                        + task.robot.third_ee.global_pose.q.tolist(),
                        "wrapped_status": wrapped.get("status"),
                        "direct_status": direct.get("status"),
                    },
                    sort_keys=True,
                )
            )
            return 0
        if trace:
            _install_trace(task)
        info = task.play_once()
        success = task.check_success()
        result = {
            "seed": seed,
            "plan_success": bool(task.plan_success),
            "check_success": bool(success),
            "stages": {
                name: bool(getattr(task, name))
                for name in (
                    "bottle_grasped_by_arm_0",
                    "bottle_placed_left",
                    "cup_grasped_by_arm_1",
                    "cup_placed_right",
                    "block_grasped_by_arm_2",
                    "block_placed_center",
                )
            },
            "motion": {
                "arm_0": path_is_finite_and_nonzero(task.left_joint_path),
                "arm_1": path_is_finite_and_nonzero(task.right_joint_path),
                "arm_2": path_is_finite_and_nonzero(task.third_joint_path),
            },
            "path_counts": {
                "arm_0": len(task.left_joint_path),
                "arm_1": len(task.right_joint_path),
                "arm_2": len(task.third_joint_path),
            },
            "stable_observation_count": task.stable_observation_count,
            "info": deepcopy(info["info"]),
            "poses_finite": bool(
                all(
                    np.isfinite(actor.get_pose().p).all()
                    and np.isfinite(actor.get_pose().q).all()
                    for actor in (task.bottle, task.cup, task.block, task.tray)
                )
            ),
        }
        result["accepted"] = bool(
            result["plan_success"]
            and result["check_success"]
            and all(result["stages"].values())
            and all(result["motion"].values())
            and result["poses_finite"]
        )
        print("TRIARM_RESULT=" + json.dumps(result, sort_keys=True))
        return 0 if result["accepted"] else 1
    finally:
        task.close_env()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--probe-piper-home", action="store_true")
    options = parser.parse_args()
    raise SystemExit(
        run_seed(
            options.seed,
            save_data=options.save_data,
            trace=options.trace,
            probe_piper_home=options.probe_piper_home,
        )
    )
