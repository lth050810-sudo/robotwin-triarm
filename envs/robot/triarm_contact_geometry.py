"""Validate explicit pad evidence; proximity contacts are not grasp proof."""
import math
import numpy as np


def moved_copy(obj,transform):
    """Move shadow geometry without sharing mutable CollisionObject poses."""
    from mplib import Pose
    from mplib.collision_detection import fcl
    t=np.asarray(transform,dtype=float)
    if (t.shape!=(4,4) or not np.isfinite(t).all() or
            not np.allclose(t[3],[0,0,0,1],atol=1e-8,rtol=0) or
            not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-5,rtol=0)
            or abs(np.linalg.det(t[:3,:3])-1)>1e-5):
        raise ValueError('Invalid rigid carried-object pose')
    return fcl.FCLObject(obj.name,Pose(t),
                         [fcl.CollisionObject(s.get_collision_geometry()) for s in obj.shapes],
                         list(obj.shape_poses))


def distance_to_triangles(point,triangles):
    triangles=np.asarray(triangles,dtype=float);p=np.asarray(point,dtype=float)
    if triangles.ndim!=3 or triangles.shape[1:]!=(3,3) or not 1<=len(triangles)<=256 or not np.isfinite(triangles).all():
        raise ValueError('Invalid contact surface triangles')
    a,b,c=triangles[:,0],triangles[:,1],triangles[:,2]
    ab=b-a;ac=c-a;normal=np.cross(ab,ac);n2=np.sum(normal*normal,axis=1)
    if np.any(n2<=1e-20):raise ValueError('Degenerate contact triangle')
    signed=np.sum((p-a)*normal,axis=1)
    projected=p-signed[:,None]/n2[:,None]*normal;ap=projected-a
    aa=np.sum(ab*ab,axis=1);bb=np.sum(ac*ac,axis=1);mix=np.sum(ab*ac,axis=1)
    first=np.sum(ap*ab,axis=1);second=np.sum(ap*ac,axis=1);denom=aa*bb-mix*mix
    u=(bb*first-mix*second)/denom;v=(aa*second-mix*first)/denom
    inside=(u>=0)&(v>=0)&(u+v<=1)
    distances=np.where(inside,np.abs(signed)/np.sqrt(n2),np.inf)
    for start,end in ((a,b),(b,c),(c,a)):
        delta=end-start;fraction=np.clip(np.sum((p-start)*delta,axis=1)/np.sum(delta*delta,axis=1),0,1)
        distances=np.minimum(distances,np.linalg.norm(p-start-fraction[:,None]*delta,axis=1))
    return float(distances.min())


def check_pad(points,pad,*,dt,force_limit,depth_limit):
    if not all(math.isfinite(x) and x>0 for x in (dt,force_limit,depth_limit)):
        raise ValueError('Invalid contact limits or timestep')
    lo=np.asarray(pad['lower'],dtype=float);hi=np.asarray(pad['upper'],dtype=float)
    reaction=np.asarray(pad['reaction'],dtype=float);axis=pad['axis']
    if (lo.shape!=(3,) or hi.shape!=(3,) or reaction.shape!=(3,) or
            not np.isfinite([lo,hi,reaction]).all() or np.any(lo>=hi) or
            abs(np.linalg.norm(reaction)-1)>1e-6 or axis not in (0,1,2)):
        raise ValueError('Invalid pad geometry')
    tolerance=float(pad['tolerance']);surface=float(pad['surface']);cosine=float(pad['normal_cosine'])
    if not math.isfinite(surface) or not 0<tolerance<=.002 or not .5<=cosine<=1:
        raise ValueError('Invalid pad surface or normal cone')
    force=0.;depth=0.;contact=False
    for point in points:
        local=np.asarray(point['local'],dtype=float);normal=np.asarray(point['normal'],dtype=float)
        impulse=np.asarray(point['impulse'],dtype=float);sep=float(point['separation'])
        if (any(v.shape!=(3,) for v in (local,normal,impulse)) or
                not np.isfinite([local,normal,impulse]).all() or not math.isfinite(sep)
                or abs(np.linalg.norm(normal)-1)>.001):
            raise ValueError('Invalid native contact sample')
        f=float(np.linalg.norm(impulse)/dt);force+=f;depth=max(depth,-sep)
        if f>.001 or sep<=.001:
            on_surface=(distance_to_triangles(local,pad['triangles'])<=tolerance if 'triangles' in pad
                        else abs(local[axis]-surface)<=tolerance)
            if (np.any(local<lo) or np.any(local>hi) or not on_surface
                    or np.dot(normal,reaction)<cosine):
                raise ValueError('Contact outside approved inner pad or normal cone')
            contact=True
    if force>force_limit:raise ValueError('Contact force limit exceeded')
    if depth>depth_limit:raise ValueError('Contact penetration limit exceeded')
    return dict(force_N=force,depth_m=depth,contact=contact,loaded=force>.05)
