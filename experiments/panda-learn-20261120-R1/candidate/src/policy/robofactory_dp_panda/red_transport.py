"""Second-block transport baseline using public wrists, holder state and release feedback."""
import numpy as np

from .foundation_settle import FoundationSettle
from .green_transport import GreenPlacement, JointPathFollower


class TriarmPlacement:
    def __init__(self, config):
        self.blue = FoundationSettle(config['config'])
        self.red = RedTransport(config['red'])
        self.green = GreenPlacement(config['green']) if 'green' in config else None

    def reset(self):
        self.blue.reset()
        self.red.reset()
        if self.green is not None:
            self.green.reset()

    def apply(self, obs, prediction):
        p = self.red.apply(obs, self.blue.apply(obs, prediction))
        if self.green is None:
            return p
        withdrawn = (self.red.path_name == 'retreat' and
                     self.red.path_index == len(self.red.cfg['paths']['retreat']))
        return self.green.apply(obs, p, withdrawn)


class RedTransport(JointPathFollower):
    def __init__(self, config):
        self.cfg = config
        self.reset()

    def reset(self):
        self.foundation = None
        self.candidate = None
        self.phase = 'transport'
        self.waited = 0
        self.lowering = 0.
        self.reset_path()
        self.middle_releasing = False

    @staticmethod
    def move(p, mask):
        return dict(p, members=mask, support=[a and b for a,b in zip(p['support'],mask)],
                    copy_grip=[g or h for g,h in zip(p['copy_grip'],mask)])

    @staticmethod
    def ee_move(p, obs, pose, companions=None):
        action = np.array(p['continuous'],dtype=float)
        ee = action[24:].reshape(3,8)
        ee[:,:7] = obs['ee'] if companions is None else companions
        ee[1,:7] = pose
        return dict(p,kind=1,continuous=action.tolist(),copy_pose=[companions is None,False,companions is None],
                    copy_grip=[True]*3,members=[False,True,True],support=[False,True,False])

    def release(self,p):
        self.phase = 'probe'
        return dict(p,kind=6,members=[False,True,False],support=[False,True,False],duration=100)

    def apply(self, obs, p):
        contact = obs['contact']
        pending = contact.get('pending')
        if p['kind']==6 and p['members']==[True,False,False]:
            self.candidate=np.asarray(obs['ee'][0][:3],dtype=float)
        if pending:
            if pending['kind']=='release' and pending['arms']==['arm_1']:
                self.middle_releasing = True
            if pending['kind']=='release' and pending['arms']==['arm_0'] and self.candidate is not None:
                self.foundation=self.candidate.copy()
            return p
        states = [contact['states'][f'arm_{i}'] for i in range(3)]
        if any(state not in ('FREE','RELEASED','HELD') for state in states):
            return p
        held = [state == 'HELD' for state in states]
        if p['kind'] in (0,1):
            p=self.move(p,held)
        if 'paths' in self.cfg and self.middle_releasing and held == [False,False,True]:
            withdrawal = self.follow_path('retreat', obs, p, held)
            if withdrawal is not None:
                return withdrawal
            if p['kind'] in (0,1):
                return dict(p, copy_pose=[True, True, p['copy_pose'][2]],
                            copy_grip=[True, True, p['copy_grip'][2]])
            return p
        if held != [False,True,True]:
            return p
        if self.cfg.get('members_only') or self.foundation is None:
            return p

        previous=obs.get('previous_result') or {}
        reason=previous.get('reason') or {}
        adjust=contact.get('release_adjustment') or {}
        if adjust.get('arm')=='arm_1' and not adjust.get('releasing'):
            if reason.get('code')=='release_approach_required':
                poses=adjust['current_ee_poses']
                goal=np.array(adjust['target_pose'],dtype=float)
                measured=poses['right'][2]
                low=max(measured-.0005,goal[2]-.0005,adjust['reference_pose'][2]-.003)
                high=min(measured,goal[2])
                if low<=high and adjust['attempts']<8:
                    goal[2]=np.clip(goal[2]-reason['gap_m'],low,high)
                    self.phase='correction'
                    self.waited=0
                    return self.ee_move(p,obs,goal,[poses['left'],poses['right'],poses['arm_2']])
            if self.phase in ('correction','settling') and previous.get('accepted'):
                if self.phase=='settling':
                    self.waited+=previous['executed_steps']
                if self.waited>=self.cfg['settle_steps']:
                    return self.release(p)
                self.phase='settling'
                return dict(p,kind=0,copy_pose=[True]*3,copy_grip=[True]*3,members=held,support=[False,True,False])
            return p

        wrist=np.asarray(obs['ee'][1][:3],dtype=float)
        landing=self.foundation+self.cfg['offset']
        offset=landing-wrist
        xy=np.linalg.norm(offset[:2])
        if self.phase=='transport':
            declared = p['kind'] in (0,1) and p['support'][1]
            if not declared and xy>self.cfg['capture_xy'] and p['kind'] not in (6,7):
                return p
            self.phase='carry' if 'paths' in self.cfg and xy>self.cfg['capture_xy'] else 'approach'

        if self.phase == 'carry':
            move = self.follow_path('carry', obs, p, held)
            if move is not None:
                return move
            self.phase = 'approach'

        # A denied coarse release has no numeric gap in the public projection.
        # Require a changed motion target before another attempt.
        denied=self.phase=='probe' and previous.get('accepted') is False
        if denied:
            self.lowering=min(.006,self.lowering+.0005)
        # The wrist is only a proxy for the cube bottom. Stop above the
        # calibrated wrist pose and ask the public release checker first.
        landing[2]+=self.cfg.get('probe_clearance_m', .0035)-self.lowering
        dz=landing[2]-wrist[2]
        if not denied and xy<=self.cfg['landing_xy'] and -.00075<=dz<=.008:
            return self.release(p)

        self.phase='approach'
        xyz=wrist.copy()
        xyz[:2]+=offset[:2]*min(1.,.03/max(xy,1e-10))
        # Complete horizontal alignment before commanding a descent over blue.
        if xy<=self.cfg['landing_xy']:
            # Reduce the command length while the wrist approaches the
            # probe plane. The simulator retains every contact/speed check.
            down_step = .025 if dz < -.020 else (.004 if dz < -.006 else .001)
            xyz[2]+=np.clip(dz,-down_step,.025)
        elif xy>self.cfg['capture_xy']:
            xyz[2]=max(wrist[2],min(wrist[2]+.015,landing[2]+self.cfg.get('hover_height',.05)))
        return self.ee_move(p,obs,np.r_[xyz,self.cfg['orientation']])

