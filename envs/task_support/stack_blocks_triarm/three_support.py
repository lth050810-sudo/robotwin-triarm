"""Three-level evidence and bounded transfer targets for the native cube task."""
import numpy as np
from .stack_support import matrix,corners,inspect_pair,StableStack

def leveling_hover(cube_matrix,support_height):
    m=matrix(cube_matrix);bottom=float(corners(m)[:,2].min())
    if not np.isfinite(support_height) or bottom<support_height+.025:
        raise ValueError('Leveling staging requires completed overhead transfer')
    target=m[:3,3].copy();target[2]+=support_height+.015-bottom
    return target

def leveling_transform(cube_matrix):
    import transforms3d as t3d
    m=matrix(cube_matrix);z=m[:3,2]/np.linalg.norm(m[:3,2]);up=np.array([0.,0.,1.])
    axis=np.cross(z,up);sine=float(np.linalg.norm(axis));tilt=float(np.arctan2(sine,np.dot(z,up)))
    if tilt>.05:raise ValueError('Carried cube is outside original upright envelope')
    if tilt<=.003:return None
    rotation=t3d.axangles.axangle2mat(axis/sine,min(.008,tilt))
    delta=np.eye(4);delta[:3,:3]=rotation;delta[:3,3]=m[:3,3]-rotation@m[:3,3]
    return delta

class StableTower:
    def __init__(self):self.interfaces=[StableStack(),StableStack()];self.passed=False
    def observe(self,step,dt,poses,velocities,*,loaded,free,no_arm_contact):
        if type(step) is not int or not np.isfinite(dt) or abs(dt-.004)>1e-9:
            raise ValueError('Invalid tower stability clock')
        v=np.asarray(velocities,dtype=float);loads=np.asarray(loaded)
        if (len(poses)!=3 or v.shape!=(3,6) or not np.isfinite(v).all()
                or loads.shape!=(3,) or loads.dtype.kind!='b' or type(free) is not bool or type(no_arm_contact) is not bool):
            raise ValueError('Invalid three-body stability evidence')
        valid=bool(loads.all() and free and no_arm_contact)
        try:
            poses=[matrix(m) for m in poses]
            for a,b in zip(poses,poses[1:]):inspect_pair(a,b,contact=True)
        except ValueError:valid=False
        # Evaluate both every step, including failures; never short-circuit clocks.
        results=[s.observe(step,dt,poses[i],poses[i+1],v[i:i+2],loaded=valid,
            free=free,no_arm_contact=no_arm_contact) for i,s in enumerate(self.interfaces)]
        self.passed=all(results);return self.passed

def top_route(cube_matrix,target_xy,support_height):
    m=matrix(cube_matrix);xy=np.asarray(target_xy,dtype=float)
    if xy.shape!=(2,) or not np.isfinite(np.r_[xy,support_height]).all() or m[2,2]<np.cos(.05):
        raise ValueError('Invalid upright top-transfer geometry')
    start=m[:3,3].copy();bottom=float(corners(m)[:,2].min())
    hover=max(float(start[2]),float(support_height)+.030+float(start[2])-bottom)
    points=[];current=start.copy()
    def segment(goal):
        nonlocal current
        distance=float(np.linalg.norm(goal-current))
        if distance<=1e-10:return
        begin=current.copy();count=int(np.ceil(distance/.080))
        for u in np.linspace(0.,1.,count+1)[1:]:points.append(begin+u*(goal-begin))
        current=goal.copy()
    segment(np.r_[current[:2],hover])
    segment(np.r_[xy,hover])
    return points
