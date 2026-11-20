"""Public-action transport of the top cube after the middle arm has withdrawn."""
import numpy as np


class JointPathFollower:
    def reset_path(self):
        self.path_name = None
        self.path_index = 0
        self.path_offset = None

    def follow_path(self, name, obs, prediction, held, arm=1):
        points = np.asarray(self.cfg['paths'][name])
        current = np.asarray(obs['control_target']).reshape(3, 8)[arm, :7]
        if self.path_name != name:
            self.path_name = name
            self.path_index = 1
            self.path_offset = current - points[0]
        while self.path_index < len(points):
            remaining = 1 - self.path_index / (len(points) - 1)
            goal = points[self.path_index] + remaining * self.path_offset
            delta = goal - current
            distance = np.max(np.abs(delta))
            if distance <= .001:
                self.path_index += 1
                continue
            cap = .12 if name == 'carry' else .30
            action = np.array(prediction['continuous'], dtype=float)
            action[8*arm:8*arm+7] = current + delta * min(1., cap / distance)
            return dict(prediction, kind=0, continuous=action.tolist(), members=held,
                        support=[i == arm and name == 'carry' for i in range(3)],
                        copy_pose=[i != arm for i in range(3)], copy_grip=[True]*3)
        return None


class GreenPlacement(JointPathFollower):
    def __init__(self, config):
        self.cfg = config
        self.reset()

    def reset(self):
        self.reset_path()
        self.middle_xyz = None
        self.home = None
        self.placed = False
        self.phase = 'carry'
        self.waited = 0
        self.lowering = 0.

    @staticmethod
    def command(p, kind, **fields):
        active = [False, False, True]
        action = dict(p, kind=kind, members=active, support=active, copy_grip=[True]*3)
        action.update(fields)
        return action

    def ee(self, p, obs, goal, poses=None):
        values = np.array(p['continuous'], dtype=float)
        targets = values[24:].reshape(3, 8)
        targets[:, :7] = obs['ee'] if poses is None else [
            poses['left'], poses['right'], poses['arm_2']]
        targets[2, :7] = goal
        return self.command(p, 1, continuous=values.tolist(), copy_pose=[poses is None,poses is None,False])

    def release(self, p):
        self.phase = 'probe'
        return self.command(p, 6, duration=100)

    def correction(self, p, obs, adjust, feedback):
        reason = feedback.get('reason') or {}
        if reason.get('code')=='release_approach_required':
            poses = adjust['current_ee_poses']
            target = np.array(adjust['target_pose'],dtype=float)
            measured = poses['arm_2'][2]
            lower = max(target[2]-.0005, measured-.0005, adjust['reference_pose'][2]-.003)
            upper = min(target[2], measured)
            if lower <= upper and adjust['attempts'] < 8:
                target[2] = np.clip(target[2]-reason['gap_m'],lower,upper)
                self.phase = 'correction'
                self.waited = 0
                return self.ee(p,obs,target,poses)
        if self.phase in ('correction','settle') and feedback.get('accepted'):
            if self.phase=='settle':
                self.waited += feedback['executed_steps']
            if self.waited >= 100:
                return self.release(p)
            self.phase = 'settle'
            return self.command(p,0,copy_pose=[True]*3)
        return self.release(p)

    def apply(self, obs, p, middle_withdrawn):
        contact = obs['contact']
        if self.home is None:
            self.home = np.asarray(obs['control_target']).reshape(3,8)[:,:7].copy()
        pending = contact['pending']
        if pending:
            if pending['kind']=='release' and pending['arms']==['arm_1']:
                self.middle_xyz = np.asarray(obs['ee'][1][:3]).copy()
            if pending['kind']=='release' and pending['arms']==['arm_2'] and self.phase=='probe':
                self.placed = True
                return self.command(p,7,duration=min(100,pending['budget']-pending['cursor']))
            return p
        states = [contact['states'][f'arm_{i}'] for i in range(3)]
        if self.placed and all(s in ('FREE','RELEASED') for s in states):
            withdrawal=self.follow_path('retreat',obs,p,[False]*3,arm=2)
            if withdrawal is not None:
                return withdrawal
            values=np.array(p['continuous'],dtype=float)
            values[:24].reshape(3,8)[:,:7]=self.home
            return self.command(p,0,continuous=values.tolist(),members=[False]*3,
                                support=[False]*3,copy_pose=[False]*3)
        if not middle_withdrawn or self.middle_xyz is None or states[2]!='HELD':
            return p
        if self.phase=='carry':
            move=self.follow_path('carry',obs,p,[False,False,True],arm=2)
            if move is not None:
                return move
            self.phase='approach'
        feedback=obs.get('previous_result') or {}
        adjust=contact.get('release_adjustment') or {}
        if adjust.get('arm')=='arm_2' and not adjust.get('releasing'):
            return self.correction(p,obs,adjust,feedback)
        if self.phase=='probe' and feedback.get('accepted') is False:
            self.lowering=min(.003,self.lowering+.0005)
        self.phase='approach'
        xyz=np.array(obs['ee'][2][:3],dtype=float)
        landing=self.middle_xyz + self.cfg['offset']
        landing[2]+=self.cfg['probe_clearance_m']-self.lowering
        diff=landing-xyz
        xy=np.linalg.norm(diff[:2])
        if xy > self.cfg['align_m']:
            # 在悬停高度调平面位置；对齐前不下降。
            xyz[:2]+=diff[:2]*min(1.,.010/xy)
        elif diff[2] >= -.00070:
            return self.release(p)
        else:
            # 下降期间维持 XY；最末一段缩小步幅，再用公开反馈微调。
            cap=.006 if diff[2] < -.009 else (.002 if diff[2] < -.003 else .001)
            xyz[2]+=max(diff[2],-cap)
        return self.ee(p,obs,np.r_[xyz,self.cfg['orientation']])

