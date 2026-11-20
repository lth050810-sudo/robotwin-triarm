"""Real SAPIEN/cuRobo stage-2 checks; run each mode in a separate process."""
import argparse
import importlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_policy_xpolicylab import load_task_args


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['tri_arm', 'dual_arm'], required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    cli = parser.parse_args()
    tri = cli.mode == 'tri_arm'
    name = 'place_three_objects_tray_triarm' if tri else 'adjust_bottle'
    args, _ = load_task_args(dict(task_name=name, task_config='triarm_clean' if tri else 'demo_clean', policy_name='control_smoke'))
    args.update(seed=0, now_ep_num=0, save_data=False, render_freq=0, eval_mode=True, need_plan=True)
    task = getattr(importlib.import_module('envs.' + name), name)()
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    checks = []
    try:
        task.setup_demo(**args)
        robot = task.robot
        sides = ['left', 'right', 'third'] if tri else ['left', 'right']
        def targets():
            return np.asarray([getattr(robot, 'get_' + s + '_arm_jointState')() for s in sides])
        def feedback():
            return np.asarray([getattr(robot, 'get_' + s + '_arm_real_jointState')() for s in sides])
        def settle():
            for _ in range(500):
                task._step_scene()
        def record(label, **extra):
            data = dict(check=label, targets=targets().tolist(), actual=feedback().tolist(), **extra)
            checks.append(data)
            print('CONTROL_CHECK=' + json.dumps(data), flush=True)
        record('initial')
        if tri:
            assert robot.get_third_gripper_val() == 1
            assert np.max(np.abs(feedback()[2, :-1] - targets()[2, :-1])) < .01
            before = feedback().copy()
            settle()
            record('idle_hold_500_steps', max_drift=float(np.max(np.abs(feedback()[:, :-1] - before[:, :-1]))))
            assert np.max(np.abs(feedback()[2, :-1] - targets()[2, :-1])) < .01
        # Move each arm separately and ensure the others retain their targets.
        for index, side in enumerate(sides):
            goal = targets()
            goal[index, 0] += .04
            task.take_action(goal.ravel(), 'qpos')
            if tri:
                assert task.last_action_result['success'], task.last_action_result
            settle()
            record('qpos_' + side)
            np.testing.assert_allclose(targets()[:, :-1], goal[:, :-1], atol=1e-4)
            assert np.max(np.abs(feedback()[:, :-1] - goal[:, :-1])) < .025
        if tri:
            goal = targets()
            goal[:, 0] += np.array([.02, -.02, .03])
            assert task.take_action(goal.ravel(), 'qpos'), task.last_action_result
            settle()
            record('qpos_three_simultaneous')
            np.testing.assert_allclose(targets()[:, :-1], goal[:, :-1], atol=1e-4)
            assert np.max(np.abs(feedback()[:, :-1] - goal[:, :-1])) < .025
        # Exercise all grippers together, including a gripper-only policy action.
        for grip in (0., 1.):
            goal = targets()
            goal[:, -1] = grip
            task.take_action(goal.ravel(), 'qpos')
            settle()
            record('gripper_' + str(grip))
            if tri:
                assert np.max(np.abs(feedback()[:, -1] - grip)) < .25
                assert robot.is_third_gripper_open() == bool(grip)
                assert robot.is_third_gripper_close() == (not bool(grip))
        # EE no-op tests the full world-frame conversion + all real planners.
        ee = np.concatenate([getattr(robot, 'get_' + s + '_ee_pose')() + [1.] for s in sides])
        before = feedback().copy()
        task.take_action(ee, 'ee')
        if tri:
            assert task.last_action_result['success'], task.last_action_result
        settle()
        record('ee_current_pose', max_joint_change=float(np.max(np.abs(feedback()[:, :-1] - before[:, :-1]))))
        assert np.max(np.abs(feedback()[:, :-1] - before[:, :-1])) < .1
        if tri:
            # A reachable small translation exercises nontrivial EE execution.
            ee = np.concatenate([getattr(robot, 'get_' + s + '_ee_pose')() + [1.] for s in sides])
            ee[16 + 2] += .01
            task.take_action(ee, 'ee')
            assert task.last_action_result['success'], task.last_action_result
            settle()
            error = float(np.linalg.norm(np.asarray(robot.get_third_ee_pose())[:3] - ee[16:19]))
            record('ee_third_translate_1cm', position_error=error)
            assert error < .015
        task.get_obs()
        summary = dict(mode=cli.mode, passed=True, checks=checks)
        (cli.output_dir / (cli.mode + '.json')).write_text(json.dumps(summary, indent=2))
        print('CONTROL_SMOKE_PASS ' + cli.mode, flush=True)
    finally:
        if hasattr(task, 'scene'):
            task.close_env(clear_cache=True)


if __name__ == '__main__':
    main()
