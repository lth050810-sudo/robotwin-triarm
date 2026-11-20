"""Pure measured geometry and per-physics-step stability for 50mm cubes."""
import itertools
import numpy as np

HALF=.025
CORNERS=np.array(list(itertools.product([-HALF,HALF],repeat=3)))
BOTTOM=np.array([[-HALF,-HALF,-HALF],[HALF,-HALF,-HALF],[HALF,HALF,-HALF],[-HALF,HALF,-HALF]])

def matrix(value):
    m=np.asarray(value,dtype=float)
    if (m.shape!=(4,4) or not np.isfinite(m).all() or not np.allclose(m[3],[0,0,0,1],atol=1e-7,rtol=0)
        or not np.allclose(m[:3,:3].T@m[:3,:3],np.eye(3),atol=2e-6,rtol=0)
        or abs(np.linalg.det(m[:3,:3])-1)>2e-6):raise ValueError('Invalid cube pose')
    return m

def angle(a,b):
    r=a[:3,:3].T@b[:3,:3]
    # atan2 avoids acos falsely resolving tiny float32 normalization errors.
    return float(np.arctan2(np.linalg.norm([r[2,1]-r[1,2],r[0,2]-r[2,0],r[1,0]-r[0,1]])/2,
                            np.clip((np.trace(r)-1)/2,-1,1)))

def corners(m):
    m=matrix(m);return CORNERS@m[:3,:3].T+m[:3,3]

def validate_support_witness(base,upper,position):
    """Non-PCM box manifolds report a reference on either opposing face.

    This is a manifold-reference check, not proof of footprint overlap or load.
    Callers must additionally enforce inspect_pair, normal, depth and force.
    The original 1mm face tolerance is applied in each actual cube frame.
    """
    p=np.asarray(position,dtype=float)
    if p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('Invalid support witness')
    on_face=False
    for transform,height in [(matrix(base),HALF),(matrix(upper),-HALF)]:
        local=(np.linalg.inv(transform)@np.r_[p,1])[:3]
        on_face=bool(on_face or (abs(local[2]-height)<=.001 and np.max(np.abs(local[:2]))<=HALF+.001))
    if not on_face:raise ValueError('Contact is outside both opposing support faces')

def _area(poly):
    p=np.asarray(poly)
    return 0. if len(p)<3 else abs(float(np.dot(p[:,0],np.roll(p[:,1],-1))-np.dot(p[:,1],np.roll(p[:,0],-1))))/2

def _clip(poly,axis,sign):
    out=[]
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        fa=sign*a[axis]-HALF;fb=sign*b[axis]-HALF
        if fa<=0:out.append(a)
        if (fa<=0)!=(fb<=0):out.append(a+(b-a)*fa/(fa-fb))
    return np.array(out)

def inspect_pair(base,upper,*,contact,proximity_only=False):
    base=matrix(base);upper=matrix(upper)
    if base[2,2]<np.cos(.01):raise ValueError('Foundation is not upright')
    relative=np.linalg.inv(base)@upper
    bottom=BOTTOM@relative[:3,:3].T+relative[:3,3]
    gap=float(bottom[:,2].min()-HALF)
    poly=bottom[:,:2];area=_area(poly);clipped=poly
    for axis in (0,1):
        for sign in (-1,1):
            if len(clipped):clipped=_clip(clipped,axis,sign)
    overlap=_area(clipped)/area if area>1e-12 else 0.
    if contact:
        if upper[2,2]<np.cos(.05):raise ValueError('Upper cube is not upright')
        if np.linalg.norm(relative[:2,3])>.003:raise ValueError('Upper cube is not centered on foundation')
        # Unloaded speculative proximity is still approach, within the original
        # 3mm feedback region. It cannot establish load or release authority.
        # Actual contact and all shadow collision checks retain the 1mm gate.
        max_gap=.003 if proximity_only else .001
        if not -.001<=gap<=max_gap:raise ValueError('Stack support gap or penetration exceeds bound')
        if overlap<.90:raise ValueError('Insufficient support footprint overlap')
    return dict(gap=gap,overlap_fraction=overlap,offset_m=float(np.linalg.norm(relative[:2,3])))

class StableStack:
    def __init__(self):self.start=None;self.reference=None;self.last_step=None;self.passed=False
    def observe(self,step,dt,base,upper,velocities,*,loaded,free,no_arm_contact):
        if type(step) is not int or abs(float(dt)-.004)>1e-9:raise ValueError('Invalid stability clock')
        duplicate=self.last_step==step
        if self.last_step is not None and step<self.last_step:raise ValueError('Reversed stability clock')
        contiguous=self.last_step is None or duplicate or step==self.last_step+1
        self.last_step=step
        try:
            inspect_pair(base,upper,contact=True)
            v=np.asarray(velocities,dtype=float)
            valid=(v.shape==(2,6) and np.isfinite(v).all() and loaded and free and no_arm_contact
                   and np.all(np.linalg.norm(v[:,:3],axis=1)<=.005)
                   and np.all(np.linalg.norm(v[:,3:],axis=1)<=.05))
            if self.reference is not None:
                valid=bool(valid and all(np.linalg.norm(matrix(now)[:3,3]-ref[:3,3])<=.003
                    and angle(ref,matrix(now))<=.02 for now,ref in zip((base,upper),self.reference)))
        except ValueError:valid=False
        if not valid or not contiguous:self.start=None;self.reference=None;self.passed=False
        if not valid:return False
        if self.start is None:
            self.start=step;self.reference=[matrix(base).copy(),matrix(upper).copy()]
        self.passed=(step-self.start)*dt>=1.-1e-12
        return self.passed
