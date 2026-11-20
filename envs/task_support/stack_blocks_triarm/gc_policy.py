"""Schedule cyclic GC between simulation steps, outside unchanged query clocks."""
import gc,time

class CycleCollection:
    def __init__(self):self.active=False;self.initial=None;self.last=None;self.events=[]
    def start(self):
        if self.active:raise RuntimeError('Collection policy already active')
        self.initial=gc.isenabled();gc.disable();self.active=True
    def before_step(self,step):
        if not self.active or type(step) is not int or step<0:raise ValueError('Invalid collection boundary')
        if gc.isenabled():raise RuntimeError('Automatic collection policy changed during probe')
        if step%250 or step==self.last:return
        start=time.monotonic();collected=gc.collect(2);end=time.monotonic();self.last=step
        self.events.append(dict(step=step,start=start,end=end,elapsed_s=end-start,collected=collected))
    def close(self):
        if not self.active:return
        if self.initial:gc.enable()
        else:gc.disable()
        self.active=False
