"""Explicit test-only geometry stand-in for existing controller/recording fixtures.

These fixtures have no collision geometry. Production never installs this guard.
Compiler and geometry contracts have separate tests with real production code.
"""
import numpy as np


class PermitExecution:
    def __init__(self, task): self.task=task
    def check(self, stage): return True
    def verify_drives(self, compiled, index): return True
    def abort(self, stage, result):
        self.task.safety_abort=True; self.task.eval_success=False
        self.task.last_action_result=dict(success=False,stage=stage,**result)
    def prepare(self, control):
        frames=[]
        count=max([0]+[len(v['position']) if k.endswith('_arm') else v['num_step'] for k,v in control.items() if v is not None])
        for i in range(count):
            frame=dict(arms=[],grippers=[])
            for side,tag in zip(('left','right','third'),('left','right','arm_2')):
                arm=control.get(side+'_arm'); grip=control.get(side+'_gripper')
                if arm is not None and i<len(arm['position']):
                    vel=np.zeros_like(arm['velocity'][i]) if i==len(arm['position'])-1 else arm['velocity'][i]
                    frame['arms'].append((tag,arm['position'][i],vel))
                if grip is not None and i<grip['num_step']:
                    frame['grippers'].append((tag,grip['result'][i],grip['per_step']))
            frames.append(frame)
        self.task.last_action_result=dict(accepted=True)
        return dict(frames=frames)
