"""Real evaluator + fixed in-process policy client + real SAPIEN take_action.

No network/model service and no success-criterion modification. Interface
acceptance is distinct from task success (the short probe should time out).
"""
import argparse
import copy
import importlib
import json
import sys
import tempfile
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import eval_policy_xpolicylab as bridge


class FixedPolicy:
    _robotwin_protocol = 'ws'

    def __init__(self, tri):
        self.sides = ('left', 'right', 'arm_2') if tri else ('left', 'right')
        self.updates = []
        self.events = []
        self.request_count = 0
        self.joint_limits = {}

    def call(self, func_name, obs=None):
        self.events.append(func_name)
        if func_name == 'update_obs':
            self.updates.append(copy.deepcopy(obs))
        if func_name != 'get_action':
            return None
        self.request_count += 1
        if self.request_count != 1:
            raise RuntimeError('Probe must complete exactly one bounded action chunk')
        state = self.updates[-1]['state']
        actions = []
        for index, side in enumerate(self.sides):
            joint_key = 'arm_2_joint_state' if side == 'arm_2' else side + '_arm_joint_state'
            goal = state[joint_key].copy()
            limits = self.joint_limits[side]
            # Measured positions can drift microscopically beyond a hard joint
            # stop. A fixed test policy must emit legal commands, not echo them.
            goal = np.clip(goal, limits[:, 0], limits[:, 1])
            goal[0] += .025
            assert np.all(goal >= limits[:,0]) and np.all(goal <= limits[:,1])
            actions.append({joint_key: goal, side + '_ee_joint_state': [.8 - index*.1]})
        pose = state[self.sides[-1] + '_ee_pose'].copy()
        pose[2] += .005
        actions.append({'action_type': 'ee', self.sides[-1] + '_ee_pose': pose})
        return {'actions': actions}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('dual_arm','tri_arm'), required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    cli = parser.parse_args()
    tri = cli.mode == 'tri_arm'
    task_name = 'place_three_objects_tray_triarm' if tri else 'adjust_bottle'
    args, _ = bridge.load_task_args(dict(task_name=task_name,
        task_config='triarm_clean' if tri else 'demo_clean', policy_name='stage4_fixed_probe'))
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=cli.mode+'-',dir=cli.output_dir))
    args.update(save_data=False,save_path=str(run),render_freq=0,eval_video_log=False)
    task = getattr(importlib.import_module('envs.'+task_name),task_name)()
    setup = task.setup_demo
    execute = task.take_action
    client = FixedPolicy(tri)
    records = []

    def setup_probe(**kwargs):
        setup(**kwargs)
        task.step_lim = len(client.sides)+1
        snapshot = task.get_obs()
        for side in client.sides:
            robot_side = 'third' if side == 'arm_2' else side
            joints = getattr(task.robot, robot_side+'_arm_joints')
            limits = np.asarray([joint.get_limits()[0] for joint in joints])
            client.joint_limits[side] = limits
            field = side if side == 'arm_2' else side+'_arm'
            measured = np.asarray(snapshot['joint_state'][field])
            print('PROBE_INITIAL_LIMITS '+json.dumps(dict(arm=side,actual=measured.tolist(),
                limits=limits.tolist(),outside=np.flatnonzero((measured<limits[:,0])|(measured>limits[:,1])).tolist())),flush=True)

    def execute_probe(action, action_type):
        before = task.get_obs()
        execute(action,action_type=action_type)
        after = task.get_obs()
        expected_dim = (7 if action_type == 'qpos' else 8)*len(client.sides)
        assert action.shape == (expected_dim,)
        if tri:
            assert task.last_action_result['success'], task.last_action_result
        if action_type == 'qpos':
            index = len(records)
            for arm_index, side in enumerate(client.sides):
                field = side+'_arm' if side!='arm_2' else side
                segment = action[arm_index*7:arm_index*7+6]
                np.testing.assert_allclose(after['control_target'][field],segment,atol=1e-5)
                if arm_index != index:
                    np.testing.assert_allclose(segment,before['control_target'][field],atol=1e-6)
            side = client.sides[index]
            field = side+'_arm' if side!='arm_2' else side
            actual_delta = float(after['joint_state'][field][0]-before['joint_state'][field][0])
            assert actual_delta > .005, (side,actual_delta)
            expected_grip = .8-index*.1
            assert abs(after['control_target'][side+'_gripper']-expected_grip)<1e-5
            records.append(dict(kind=action_type,arm=side,dimension=expected_dim,actual_joint0_delta=actual_delta))
        else:
            side = client.sides[-1]
            error = float(np.linalg.norm(after['ee_state'][side+'_endpose'][:3]-action[-8:-5]))
            assert error < .015, error
            records.append(dict(kind=action_type,arm=side,dimension=expected_dim,ee_position_error_m=error))

    task.setup_demo = setup_probe
    task.take_action = execute_probe
    print('EVAL_BRIDGE_START '+str(run),flush=True)
    try:
        next_seed, task_successes = bridge.eval_remote_policy(task_name,task,args,client,0,
            usr_args={'expert_check':False,'frequency':30,'action_type':'joint'},
            test_num=1,instruction_type=None)
        assert len(records)==len(client.sides)+1, records
        assert len(client.updates)==len(records)
        assert next_seed==1 and client.request_count==1
        assert all(x['additional_info']['state_source']=='joint_state' for x in client.updates)
        if tri:
            assert 'arm_2_joint_state' in client.updates[0]['state']
            assert 'cam_third_wrist' in client.updates[0]['vision']
        assert {'prepare_case','reset','trial_end'}.issubset(client.events)
        result=dict(passed=True,mode=cli.mode,task_name=task_name,records=records,
            observation_updates=len(client.updates),task_successes=task_successes,
            interface_only=True,network_transport_tested=False)
        (run/'result.json').write_text(json.dumps(result,indent=2))
        print('EVAL_BRIDGE_SMOKE_PASS '+json.dumps(result),flush=True)
    finally:
        if hasattr(task,'scene'):
            task.close_env(clear_cache=True)


if __name__=='__main__':
    main()
