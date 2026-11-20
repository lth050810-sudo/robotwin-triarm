"""Task-local native Z-up cube grasp fitting; no robot bias modifications."""
import numpy as np

def panda_opening_ready(q,v,targets):
    q=np.asarray(q);v=np.asarray(v);targets=np.asarray(targets)
    if (q.shape!=(2,) or v.shape!=(2,) or targets.shape!=(2,)
            or not np.isfinite(np.r_[q,v,targets]).all()
            or np.any(abs(targets-.04)>1e-6)):
        raise ValueError('Panda open target changed or feedback invalid')
    return bool(np.all(abs(q-.04)<=.00065) and np.all(abs(v)<=.001))

def panda_grasp_rotations(base_yaw):
    """Reference +X approaches vertically; try four cube-face wrist rotations."""
    if not np.isfinite(base_yaw):raise ValueError('Invalid Panda base yaw')
    down=np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
    result=[]
    for offset in (0.,np.pi/2,np.pi,-np.pi/2):
        angle=base_yaw+offset;c=np.cos(angle);s=np.sin(angle)
        result.append(np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])@down)
    return result

def fit_grasp(center, rotation, finger_vertices_tcp, pad_centers_tcp, table_z,
              half_size=.025, clearance=.001):
    center=np.asarray(center,dtype=float);rotation=np.asarray(rotation,dtype=float)
    vertices=np.asarray(finger_vertices_tcp,dtype=float);pads=np.asarray(pad_centers_tcp,dtype=float)
    if (center.shape!=(3,) or rotation.shape!=(3,3) or vertices.ndim!=2 or vertices.shape[1]!=3
            or not len(vertices) or pads.shape!=(2,3) or
            not all(np.isfinite(v).all() for v in (center,rotation,vertices,pads))
            or not np.isfinite([table_z,half_size,clearance]).all()
            or half_size<=.005 or clearance<0
            or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-6)
            or abs(np.linalg.det(rotation)-1)>1e-6):
        raise ValueError('Invalid loaded grasp geometry')
    # Put the midpoint of the two approved inner pads at cube center first.
    target=center-rotation@pads.mean(axis=0)
    lowest=float((vertices@rotation.T+target)[:,2].min())
    rise=max(0.,table_z+clearance-lowest)
    target[2]+=rise
    pad_z=(pads@rotation.T+target)[:,2]
    # Keep BOTH pad centers inside the cube, with 5mm to its top/bottom.
    if np.any(np.abs(pad_z-center[2])>half_size-.005):
        raise ValueError('No centered pad fit above table for this orientation')
    return target,dict(table_clearance_m=float((vertices@rotation.T+target)[:,2].min()-table_z),
                       local_rise_m=rise,pad_centers_world=pads@rotation.T+target,
                       tcp_from_cube=target-center)
