"""Real SAPIEN oracle wiring; fixtures are NOT a completed robot task.

Default: action feedback, duplicate queries, real gripper contact identity,
and episode reset. --expert additionally runs the unchanged expert plan.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import sapien

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.eval_policy_xpolicylab import load_task_args
from envs.place_three_objects_tray_triarm import place_three_objects_tray_triarm as Task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--expert',action='store_true')
    cli = parser.parse_args()
    cli.output_dir.mkdir(parents=True,exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix='expert-' if cli.expert else 'fixture-',dir=cli.output_dir))
    args,_ = load_task_args(dict(task_name='place_three_objects_tray_triarm',task_config='triarm_clean',policy_name='stage5_probe'))
    args.update(save_data=False,save_path=str(run),render_freq=0,eval_video_log=False,seed=0,now_ep_num=0)
    task = Task()
    result = dict(kind='expert' if cli.expert else 'fixture',seed=0)
    try:
        task.setup_demo(**args)
        if cli.expert:
            task.play_once()
            result.update(success=bool(task.check_success()),plan_success=bool(task.plan_success),
                stages={key:bool(getattr(task,key)) for role in task._SUCCESS_ROLES for key in role[3:]},
                motion=task.arm_motion_valid, stable_count=task.stable_observation_count,
                positions={name:getattr(task,name).get_pose().p.tolist() for name in ('bottle','cup','block')})
            print('EXPERT_DIAGNOSTIC '+json.dumps(result),flush=True)
        else:
            step = task._sim_step
            for _ in range(100):
                assert not task.check_success()
            assert task.stable_observation_count == 0 and task._sim_step == step
            result['queries_no_physics'] = True
            obs = task.get_obs()
            goal = obs['control_target']['vector'].copy()
            for i,side in enumerate(('left','right','third')):
                joints = getattr(task.robot,side+'_arm_joints')
                limits = np.asarray([j.get_limits()[0] for j in joints])
                goal[i*7:i*7+6] = np.clip(goal[i*7:i*7+6],limits[:,0],limits[:,1])
                goal[i*7] += .025
            task.take_action(goal,action_type='qpos')
            assert task.last_action_result['success'], task.last_action_result
            assert all(task.arm_motion_valid.values()),task.arm_motion_valid
            assert task._success_last_step == task._sim_step
            assert not task.check_success()
            result['actual_motion'] = task.arm_motion_valid.copy()
            # External test fixture only: intersect a bottle with a real finger.
            # Production task code never teleports objects.
            finger = task.robot.left_gripper[0][0].child_link
            pose = finger.entity.get_pose()
            task.bottle.actor.set_pose(sapien.Pose(pose.p-[0,0,.04],[.5,.5,.5,.5]))
            found = False
            for _ in range(5):
                task._step_scene()
                if task._actor_contacts_arm_gripper(task.bottle,'arm_0'):
                    found = True
                    break
            assert found, 'Real finger-contact fixture did not produce a contact'
            assert not task._actor_contacts_arm_gripper(task.bottle,'arm_2')
            result['real_contact_identity'] = True
            assert not task.bottle_grasped_by_arm_0  # open finger is not a grasp
            task.close_env()
            task.setup_demo(**args)
            assert not task.check_success()
            assert not any(task.arm_motion_valid.values())
            assert task.stable_observation_count == 0
            result['episode_reset'] = True
            result['passed'] = True
            print('SUCCESS_ORACLE_SMOKE_PASS '+json.dumps(result),flush=True)
        (run/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print('RESULT_FILE '+str(run/'result.json'),flush=True)
    finally:
        task.close_env()


if __name__ == '__main__':
    main()
