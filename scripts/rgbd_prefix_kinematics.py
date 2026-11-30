"""Local Panda IK from static robot calibration. No simulator or object access."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation


def pose_matrix(pose):
    pose=np.asarray(pose,float)
    if pose.shape!=(7,) or not np.isfinite(pose).all():raise ValueError('Invalid robot pose')
    matrix=np.eye(4);matrix[:3,3]=pose[:3]
    matrix[:3,:3]=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix()
    return matrix


class PandaKinematics:
    def __init__(self,urdf_text,base_poses):
        if len(base_poses)!=3:raise ValueError('Three calibrated robot bases required')
        self.bases=[pose_matrix(p) for p in base_poses]
        xml=ET.fromstring(urdf_text)
        joints={j.find('child').attrib['link']:j for j in xml.findall('joint')}
        chain=[];link='panda_hand'
        while link in joints:
            j=joints[link];chain.insert(0,j);link=j.find('parent').attrib['link']
        self.chain=[];self.limits=np.empty((7,2));seen=[]
        for j in chain:
            origin=j.find('origin');m=np.eye(4)
            if origin is not None:
                m[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
                m[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
            index=None;axis=None
            if j.attrib['type']!='fixed':
                if j.attrib['type']!='revolute':raise ValueError('Unsupported Panda chain joint')
                index=[f'panda_joint{i+1}' for i in range(7)].index(j.attrib['name'])
                axis=np.fromstring(j.find('axis').get('xyz'),sep=' ')
                limit=j.find('limit');self.limits[index]=[float(limit.get('lower')),float(limit.get('upper'))]
                seen.append(index)
            self.chain.append((m,index,axis))
        if sorted(seen)!=list(range(7)):raise ValueError('Incomplete Panda calibration')
        self.delta=np.array([[0.,0.,1.],[0.,-1.,0.],[1.,0.,0.]])

    def forward(self,q,arm,*,jacobian=False):
        q=np.asarray(q,float)
        if q.shape!=(7,) or not np.isfinite(q).all() or arm not in (0,1,2):raise ValueError('Invalid robot joints')
        m=self.bases[arm].copy();axes={}
        for origin,index,axis in self.chain:
            m=m@origin
            if index is not None:
                axes[index]=(m[:3,3].copy(),m[:3,:3]@axis)
                r=np.eye(4);r[:3,:3]=Rotation.from_rotvec(axis*q[index]).as_matrix();m=m@r
        ee=m.copy();ee[:3,3]+=m[:3,:3]@np.array([0.,0.,-.04]);ee[:3,:3]=m[:3,:3]@self.delta
        if not jacobian:return ee
        j=np.empty((6,7))
        for index,(point,axis) in axes.items():j[:,index]=np.r_[np.cross(axis,ee[:3,3]-point),axis]
        return ee,j

    def solve(self,current,target,arm):
        q=np.asarray(current,float).copy();target=np.asarray(target,float)
        if (target.shape!=(4,4) or not np.isfinite(target).all()
                or not np.allclose(target[:3,:3].T@target[:3,:3],np.eye(3),atol=1e-6)
                or not np.isclose(np.linalg.det(target[:3,:3]),1.,atol=1e-6)):
            raise ValueError('Invalid robot target transform')
        start=self.forward(q,arm);q0=q.copy()
        if (np.linalg.norm(target[:3,3]-start[:3,3])>.04
                or Rotation.from_matrix(target[:3,:3]@start[:3,:3].T).magnitude()>.03):
            raise ValueError('Local held-motion request exceeds solver scope')
        for _ in range(40):
            actual,j=self.forward(q,arm,jacobian=True)
            error=np.r_[target[:3,3]-actual[:3,3],Rotation.from_matrix(target[:3,:3]@actual[:3,:3].T).as_rotvec()]
            if np.linalg.norm(error[:3])<2e-6 and np.linalg.norm(error[3:])<2e-5:
                if np.any(q<self.limits[:,0]) or np.any(q>self.limits[:,1]) or np.max(abs(q-q0))>.25:
                    raise ValueError('Local IK violates original limits/locality')
                return q
            step=j.T@np.linalg.solve(j@j.T+1e-8*np.eye(6),error)
            step*=min(1.,.04/max(float(np.max(abs(step))),1e-12));q+=step
            if np.any(q<self.limits[:,0]) or np.any(q>self.limits[:,1]):raise ValueError('Local IK leaves original joint limits')
        raise ValueError('Local IK did not converge')
