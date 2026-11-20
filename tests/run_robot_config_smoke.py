"""GPU initialization acceptance test, without policy inference or expert rollout.

Run from the RoboTwin root, using an environment with SAPIEN/cuRobo installed.
Use a separate process per case to release renderer/CUDA resources reliably.
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entrypoint", choices=("collect", "eval"), required=True)
    parser.add_argument("--mode", choices=("dual_arm", "tri_arm"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    cli = parser.parse_args()
    is_tri = cli.mode == "tri_arm"
    task_name = "place_three_objects_tray_triarm" if is_tri else "adjust_bottle"
    task_config = "triarm_clean" if is_tri else "demo_clean"
    if cli.entrypoint == "collect":
        from scripts.collect_data import load_task_args
        args, name = load_task_args(task_name, task_config)
    else:
        from scripts.eval_policy_xpolicylab import load_task_args
        args, name = load_task_args({
            "task_name": task_name, "task_config": task_config, "policy_name": "initialization_smoke",
        })
    args.update(seed=cli.seed, now_ep_num=0, save_data=False, render_freq=0,
                eval_mode=cli.entrypoint == "eval", need_plan=True)
    task_class = getattr(importlib.import_module(f"envs.{task_name}"), task_name)
    task = task_class()
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    args["save_path"] = str(cli.output_dir / "unused_data")
    case = f"{cli.mode}_{cli.entrypoint}"
    print(f"SMOKE_START {case}", flush=True)
    try:
        task.setup_demo(**args)
        robot = task.robot
        assert task.robot_mode == cli.mode
        assert len(robot.left_arm_joints) == 6
        assert len(robot.right_arm_joints) == 6
        np.testing.assert_allclose(robot.left_entity.get_root_pose().p, [0, -0.65, 0], atol=1e-5)
        main_q = np.asarray(robot.left_entity.get_root_pose().q)
        expected_main_q = np.asarray([1, 0, 0, 1]) / np.sqrt(2)
        assert abs(float(np.dot(main_q / np.linalg.norm(main_q), expected_main_q))) > 1 - 1e-5
        assert robot.left_entity is robot.right_entity
        joint_states = [robot.get_left_arm_real_jointState(), robot.get_right_arm_real_jointState()]
        roots = {"main": robot.left_entity.get_root_pose().p.tolist()}
        if is_tri:
            assert len(robot.third_arm_joints) == 6
            assert robot.third_entity is not robot.left_entity
            assert robot.third_arm_id == "arm_2"
            np.testing.assert_allclose(robot.third_entity.get_root_pose().p, [0, 0.55, 0.75], atol=1e-5)
            third_q = np.asarray(robot.third_entity.get_root_pose().q)
            expected_third_q = np.asarray([1, 0, 0, -1]) / np.sqrt(2)
            assert abs(float(np.dot(third_q / np.linalg.norm(third_q), expected_third_q))) > 1 - 1e-5
            joint_states.append(robot.get_third_arm_real_jointState())
            roots["third"] = robot.third_entity.get_root_pose().p.tolist()
        else:
            assert not hasattr(robot, "third_entity")
        assert all(len(values) == 7 and np.isfinite(values).all() for values in joint_states)
        obs = task.get_obs()
        expected_cameras = {"head_camera", "left_camera", "right_camera"}
        if is_tri:
            expected_cameras.add("third_camera")
        assert expected_cameras.issubset(obs["observation"]), list(obs["observation"])
        image_shapes = {}
        for camera_name in sorted(expected_cameras):
            rgb = np.asarray(obs["observation"][camera_name]["rgb"])
            assert rgb.ndim == 3 and rgb.shape[-1] == 3 and np.isfinite(rgb).all()
            # Both demo_clean and triarm_clean configure D435 (240 x 320) cameras.
            assert rgb.shape == (240, 320, 3), f"Unexpected configured resolution: {camera_name} {rgb.shape}"
            assert rgb.std() > 0, f"Empty camera image: {camera_name}"
            image_shapes[camera_name] = list(rgb.shape)
            Image.fromarray(rgb.astype(np.uint8)).save(cli.output_dir / f"{case}_{camera_name}.png")
        if cli.entrypoint == "eval":
            assert task.step_lim == (1000 if is_tri else 400)
        summary = {
            "case": case, "task": task_name, "seed": cli.seed, "embodiment": name,
            "arm_joint_dims": args["arm_joint_dims"], "joint_action_dim": args["joint_action_dim"],
            "root_positions": roots, "joint_states": [list(map(float, state)) for state in joint_states],
            "root_orientation_checked": True,
            "camera_shapes": image_shapes, "eval_step_limit": task.step_lim, "passed": True,
        }
        (cli.output_dir / f"{case}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("SMOKE_RESULT=" + json.dumps(summary), flush=True)
    finally:
        if hasattr(task, "scene"):
            task.close_env(clear_cache=True)


if __name__ == "__main__":
    main()
