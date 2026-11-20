"""Optional first-block settling policy for the three-Panda baseline."""
import numpy as np


class FoundationSettle:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.phase = 'outside'
        self.settled = 0

    def apply(self, obs, prediction):
        c = obs['contact']
        if c['pending'] is not None or any(c['states'].get(f'arm_{i}') != 'HELD' for i in range(3)):
            self.reset()
            return prediction
        adjust = c.get('release_adjustment')
        feedback = obs.get('previous_result') or {}
        reason = feedback.get('reason') or {}
        active = bool(adjust and adjust['arm'] == 'arm_0' and not adjust['releasing'])
        if active and reason.get('code') == 'release_approach_required':
            poses = adjust['current_ee_poses']
            target = np.array(adjust['target_pose'],dtype=float)
            measured = poses['left'][2]
            # Intersect the permitted incremental, measured-tracking and total travel.
            lower = max(target[2] - .0005, measured - .0005,
                        adjust['reference_pose'][2] - .003)
            upper = min(target[2], measured)
            if lower > upper or adjust['attempts'] >= 8:
                self.phase = 'attempted'
                return prediction
            target[2] = np.clip(target[2] - reason['gap_m'], lower, upper)
            action = np.asarray(prediction['continuous'],dtype=float).copy()
            ee = action[24:].reshape(3,8)
            ee[:,:7] = [target, poses['right'], poses['arm_2']]
            self.phase = 'correcting'
            self.settled = 0
            return dict(prediction,kind=1,continuous=action.tolist(),members=[True]*3,
                        support=[True,False,False],copy_pose=[False]*3,copy_grip=[True]*3)
        if self.phase == 'correcting':
            if not feedback.get('accepted'):
                self.phase = 'attempted'
                return prediction
            self.phase = 'outside'  # The correction itself is not settling time.
        relative = np.array(obs['ee'][0][:3], dtype=float)
        relative[:2] -= obs['goal_xy_m']
        offset = relative - self.config['relative_xyz']
        if not active and (np.linalg.norm(offset[:2]) > self.config['xy_radius'] or abs(offset[2]) > self.config['z_radius']):
            self.reset()
            return prediction
        if self.phase == 'attempted':
            return prediction
        if self.phase == 'settling':
            previous = obs.get('previous_result') or {}
            steps = previous.get('executed_steps', 0)
            if previous.get('accepted') is not True or not steps:
                self.phase = 'attempted'
                return prediction
            self.settled += steps
        # The public contact request is also the physical readiness check.
        # A rejected fine approach enters the correction-and-settle branch above.
        first_attempt = self.phase == 'outside' and not active
        if first_attempt or self.settled >= self.config['settle_steps']:
            self.phase = 'attempted'
            return dict(prediction,kind=6,members=[True,False,False],support=[True,False,False],
                        duration=self.config['duration'])
        self.phase = 'settling'
        return dict(prediction,kind=0,members=[True]*3,support=[True,False,False],
                    copy_pose=[True]*3,copy_grip=[True]*3)

