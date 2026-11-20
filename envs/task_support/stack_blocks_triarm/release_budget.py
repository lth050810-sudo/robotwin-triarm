"""Episode-local release corrections; limits include explicit settling holds."""
import numpy as np


def _pose(value):
    value=np.array(value,dtype=float,copy=True)
    if value.shape!=(7,) or not np.isfinite(value).all():
        raise ValueError('Invalid release adjustment pose')
    norm=np.linalg.norm(value[3:])
    if norm<1e-8:raise ValueError('Invalid release adjustment rotation')
    value[3:]/=norm
    return value


class ReleaseBudget:
    def __init__(self, reference, *, step, dt):
        if type(step) is not int or step<0 or not np.isfinite(dt) or dt<=0:
            raise ValueError('Invalid release adjustment clock')
        self.reference=_pose(reference)
        self.target=self.reference.copy()
        self.start=step;self.dt=float(dt);self.attempt_start=None
        self.attempts=0;self.ready=True

    def retry(self):
        """Only the controller's physical release rejection may permit retry."""
        self.ready=True

    def _clock(self,step,dt):
        if (type(step) is not int or step<self.start or not np.isfinite(dt)
                or abs(dt-self.dt)>1e-12):
            raise ValueError('Release adjustment clock changed')

    def begin(self,target,measured,*,step):
        self._clock(step,self.dt)
        target=_pose(target);measured=_pose(measured)
        increment=self.target[2]-target[2]
        cumulative=self.reference[2]-target[2]
        tracking=measured[2]-target[2]
        same_rotation=min(np.linalg.norm(target[3:]-self.reference[3:]),
                          np.linalg.norm(target[3:]+self.reference[3:]))<=1e-7
        if (not self.ready or self.attempts>=8 or (step-self.start)*self.dt>=6.
                or not np.allclose(target[:2],self.reference[:2],atol=1e-9,rtol=0)
                or not same_rotation or not -1e-12<=increment<=.0005+1e-12
                or not -1e-12<=cumulative<=.003+1e-12
                or not -1e-12<=tracking<=.0005+1e-12):
            raise ValueError('Release adjustment target or cumulative budget exceeded')
        self.target=target;self.attempts+=1;self.attempt_start=step;self.ready=False

    def before_step(self,step,dt):
        self._clock(step,dt)
        if (self.attempt_start is None or step<self.attempt_start
                or step-self.attempt_start>=250 or (step+1-self.start)*dt>6.+1e-12):
            raise ValueError('Release adjustment frame/time budget exhausted')
