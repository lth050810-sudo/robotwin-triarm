"""Dense command/feedback evidence; it never issues a robot command."""
from copy import deepcopy
import math
from .collection_contract import plain


def read_snapshot(task):
    from envs.utils.recording import capture_joint_snapshot
    measured,targets=capture_joint_snapshot(task.robot,tri_arm=True)
    drives=[]
    for side in ('left','right','third'):
        art=getattr(task.robot,side+'_entity')
        joints=[]
        for joint in art.get_active_joints():
            force=float(joint.get_force_limit())
            joints.append(dict(name=joint.get_name(),target=plain(joint.get_drive_target()),
                velocity_target=plain(joint.get_drive_velocity_target()),stiffness=float(joint.get_stiffness()),
                damping=float(joint.get_damping()),force_limit='unlimited' if force==math.inf else force,
                mode=joint.get_drive_mode()))
        drives.append(dict(side=side,joints=joints))
    return plain(dict(measured=measured,targets=targets,drives=drives))


def _finite(value):
    if isinstance(value,float) and not math.isfinite(value):raise ValueError('Nonfinite command/feedback evidence')
    if isinstance(value,dict):
        for v in value.values():_finite(v)
    if isinstance(value,list):
        for v in value:_finite(v)


class StepJournal:
    def __init__(self,task,reader=read_snapshot):
        self.task=task;self.reader=reader;self.frames=[];self.samples=[];self.pending=None
        self.last_step=task._sim_step;self.last_time=task._sim_time
        self.initial=dict(step=self.last_step,time=self.last_time,**self.snapshot())

    def snapshot(self):
        row=plain(deepcopy(self.reader(self.task)));_finite(row)
        if (not isinstance(row,dict) or set(row)!={'measured','targets','drives'}
                or any(len(row[k].get('vector',[]))!=24 for k in ('measured','targets'))):
            raise ValueError('Incomplete Panda state/command snapshot')
        return row

    def before_step(self,control_sequence=None):
        task=self.task
        if self.pending is not None:raise ValueError('Unconsumed pre-physics command snapshot')
        if task._sim_step!=self.last_step or abs(task._sim_time-self.last_time)>1e-9:
            raise ValueError('Unrecorded physics before command snapshot')
        self.pending=dict(start_step=task._sim_step,start_time=task._sim_time,
                          phase=task.factory_phase,control_sequence=control_sequence,before=self.snapshot())

    def after_step(self,rejected=False):
        task=self.task;row=self.pending
        if row is None:raise ValueError('Missing pre-physics command snapshot')
        if task._sim_step!=row['start_step']+1 or abs(task._sim_time-row['start_time']-.004)>1e-9:
            raise ValueError('Nonconsecutive or uncalibrated recorded physics')
        after=self.snapshot()
        self.frames.append(dict(row,end_step=task._sim_step,end_time=task._sim_time,after=after,rejected=bool(rejected)))
        self.pending=None;self.last_step=task._sim_step;self.last_time=task._sim_time

    def sample(self,index):
        task=self.task
        if type(index) is not int or index!=len(self.samples):raise ValueError('Nonconsecutive image sample index')
        if self.samples and task._sim_step<=self.samples[-1]['step']:raise ValueError('Nonadvancing image sample')
        if self.pending is not None or task._sim_step!=self.last_step:raise ValueError('Image sampled outside a completed physical state')
        self.samples.append(dict(frame_index=index,step=task._sim_step,time=task._sim_time,**self.snapshot()))
