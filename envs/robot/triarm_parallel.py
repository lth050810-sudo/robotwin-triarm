"""Opt-in expert parallel timing and measured-motion evidence."""
from copy import deepcopy
import numpy as np
import time

SIDES=('left','right','third')

def choose_schedule(control,starts,probe,*,recorded=None):
    """Collision-only bounded yielding, sharing one 15s search deadline.

    Original points, velocities and control cadence are retained. Delayed arms
    retain their previous drive target; mask rows send no premature commands.
    No full serial fallback and no retry of unknown or timed-out geometry.
    """
    nonempty={k:v for k,v in control.items() if v is not None}
    if any(k not in {s+'_arm' for s in SIDES} for k in nonempty):raise ValueError('Only arm paths may be coordinated')
    base=synchronized_controls({k[:-4]:v for k,v in nonempty.items()})
    waits=(62,125,250,500)
    def candidate(delays):
        if not isinstance(delays,dict) or len(delays)>1 or any(s+'_arm' not in base or type(n) is not int or n not in waits for s,n in delays.items()):
            raise ValueError('Invalid recorded delay')
        result=deepcopy(base)
        for side,n in delays.items():
            plan=result[side+'_arm'];p=np.asarray(plan['position']);v=np.asarray(plan['velocity']);start=np.asarray(starts[side],dtype=float)
            if start.shape!=(p.shape[1],) or not np.isfinite(start).all() or n+len(p)>50000:raise ValueError('Invalid held starting target')
            plan['position']=np.vstack([np.tile(start,(n,1)),p]);plan['velocity']=np.vstack([np.zeros((n,p.shape[1])),v])
            plan['update_mask']=np.r_[np.zeros(n,dtype=bool),np.ones(len(p),dtype=bool)]
        return result
    options=[recorded] if recorded is not None else [{}]+[{s:n} for n in waits for s in SIDES if s+'_arm' in base]
    deadline=time.monotonic()+15.;attempts=[]
    for delays in options:
        prepared=candidate(delays);remaining=deadline-time.monotonic()
        if remaining<=0:raise ValueError('Coordination budget exhausted')
        answer=probe(prepared,remaining)
        if time.monotonic()>deadline:raise ValueError('Late coordination result')
        attempts.append(dict(delays=dict(delays),result=deepcopy(answer)))
        if answer.get('accepted') is True:return prepared,dict(delays=dict(delays),attempts=attempts)
        if answer.get('reason')!='COLLISION':raise ValueError('Unverified coordination: '+str(answer))
    raise ValueError('No collision-free bounded parallel schedule: '+str(attempts))

def synchronized_controls(plans):
    if not isinstance(plans,dict) or not plans or set(plans)-set(SIDES):
        raise ValueError('Unknown parallel arm group')
    result={}
    for side,plan in plans.items():
        if not isinstance(plan,dict) or set(plan)!={'status','position','velocity'} or plan['status']!='Success':
            raise ValueError('Parallel plan must be an unmodified successful trajectory')
        p=np.asarray(plan['position'],dtype=float);v=np.asarray(plan['velocity'],dtype=float)
        if p.ndim!=2 or not p.size or len(p)>50000 or p.shape!=v.shape or not np.isfinite(p).all() or not np.isfinite(v).all():
            raise ValueError('Invalid parallel trajectory')
        result[side+'_arm']=deepcopy(plan)
    return result

class MotionAudit:
    """Measure actual motion, never inferred from command or cache lengths."""
    def __init__(self):self.rows=[];self._previous=None;self._summary={};self._run=0.
    def sample(self,step,dt,positions,phase):
        q={s:np.array(positions[s],dtype=float,copy=True) for s in SIDES}
        if type(step) is not int or not np.isfinite(dt) or dt<=0 or any(v.ndim!=1 or not v.size or not np.isfinite(v).all() for v in q.values()):
            raise ValueError('Invalid motion evidence')
        previous=self._previous
        if previous is not None and step<=previous[0]:raise ValueError('Motion steps must strictly increase')
        active={s:False for s in SIDES}
        if previous is not None and step==previous[0]+1 and previous[2]==phase:
            if any(q[s].shape!=previous[1][s].shape for s in SIDES):raise ValueError('Joint layout changed')
            active={s:bool(np.max(np.abs(q[s]-previous[1][s]))/dt>.02) for s in SIDES}
        self._run=self._run+dt if all(active.values()) else 0.
        row=self._summary.setdefault(phase,dict(three_arm_seconds=0.,longest_three_arm_seconds=0.,moving_seconds={s:0. for s in SIDES}))
        if all(active.values()):row['three_arm_seconds']+=dt
        row['longest_three_arm_seconds']=max(row['longest_three_arm_seconds'],self._run)
        for s in SIDES:
            if active[s]:row['moving_seconds'][s]+=dt
        self.rows.append(dict(step=step,phase=phase,q={s:v.tolist() for s,v in q.items()},moving=active))
        self._previous=(step,q,phase)
    def summary(self):return deepcopy(self._summary)
