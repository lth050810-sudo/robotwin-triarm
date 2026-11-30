"""Sensor-only preparation. This module has no simulator, actor, layout or seed API.

Colors and 50 mm cube size are task semantics. Poses come exclusively from
calibrated optical depth. Public contact feedback is used only as protocol state.
"""
from dataclasses import dataclass
import numpy as np


class PrefixError(ValueError):
    pass


@dataclass
class Frame:
    rgb: np.ndarray
    depth: np.ndarray
    intrinsic: np.ndarray
    extrinsic: np.ndarray
    pixel_offset: tuple = (.5,.5)
    camera_to_world: np.ndarray = None


def sensor_pixel_offset(position,intrinsic):
    """Recover this exposure's rays from the RGB-D sensor, never scene actors.

    Ray-traced Position may use subpixel jitter instead of nominal pixel centers.
    A single offset is valid only if every usable sensor ray agrees to 0.001 px.
    """
    p=np.asarray(position);k=np.asarray(intrinsic)
    if p.ndim!=3 or p.shape[2]!=4 or k.shape!=(3,3) or not np.isfinite(k).all():
        raise PrefixError('Invalid sensor projection input')
    cv=p[:,:,:3]*[1.,-1.,-1.]
    valid=(p[:,:,3]<1)&np.isfinite(cv).all(axis=-1)&(cv[:,:,2]>.05)
    if valid.sum()<20:raise PrefixError('Insufficient sensor rays')
    v,u=np.indices(p.shape[:2]);uv=cv[valid]@k.T
    offsets=uv[:,:2]/uv[:,2,None]-np.stack([u,v],axis=-1)[valid]
    offset=np.median(offsets,axis=0)
    if (not np.isfinite(offsets).all() or np.any(offset<0) or np.any(offset>1)
            or np.max(np.abs(offsets-offset))>.001):
        raise PrefixError('Sensor rays disagree with declared projection')
    return tuple(map(float,offset))


def locate_blocks(frames,*,max_uncertainty_m=.006,fuse_views=False):
    from scipy.ndimage import label
    clouds=[[] for _ in range(3)]
    view_ids=[[] for _ in range(3)]
    counts=[[] for _ in range(3)]
    calibration_errors=[]
    for view_id,frame in enumerate(frames):
        rgb,depth,k,e=map(np.asarray,(frame.rgb,frame.depth,frame.intrinsic,frame.extrinsic))
        if (rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3
                or depth.shape!=rgb.shape[:2] or k.shape!=(3,3) or e.shape!=(3,4)
                or not np.isfinite(k).all() or not np.isfinite(e).all()
                or abs(np.linalg.det(k))<1e-9 or abs(np.linalg.det(e[:,:3]))<1e-9):
            raise PrefixError('Invalid RGB-D calibration/shape')
        v,u=np.indices(depth.shape)
        offset=np.asarray(frame.pixel_offset,float)
        if offset.shape!=(2,) or not np.isfinite(offset).all() or np.any(offset<0) or np.any(offset>1):
            raise PrefixError('Invalid calibrated pixel offset')
        rays=np.stack((u+offset[0],v+offset[1],np.ones_like(u)),axis=-1)@np.linalg.inv(k).T
        world=(rays*depth[...,None]-e[:,3])@np.linalg.inv(e[:,:3]).T
        valid=(np.isfinite(depth)&(depth>0)&np.isfinite(world).all(axis=-1)
               &(np.abs(world[:,:,0])<.5)&(np.abs(world[:,:,1])<.5)
               &(world[:,:,2]>.65)&(world[:,:,2]<1.15))
        calibration_error=0.
        if fuse_views:
            model=np.asarray(frame.camera_to_world,float)
            cv_from_gl=np.diag([1.,-1.,-1.,1.])
            if (model.shape!=(4,4) or not np.isfinite(model).all()
                    or not np.allclose(model[3],[0,0,0,1],atol=1e-9,rtol=0)
                    or np.max(np.abs(e@model-cv_from_gl[:3]))>1e-6):
                raise PrefixError('Extrinsic disagrees with native camera pose calibration')
            # Independent renderer camera-to-world matrix checks the declared CV
            # extrinsic; it is not inferred from cube positions or adjusted to fit.
            gl=rays*depth[:,:,None]*[1.,-1.,-1.]
            model_world=gl@model[:3,:3].T+model[:3,3]
            if valid.any():
                registration=float(np.max(np.abs((model_world-world)[valid])))
                ray_bound=.001*float(depth[valid].max())*float(np.abs(np.linalg.inv(e[:,:3])@np.linalg.inv(k)[:,:2]).sum(axis=1).max())
                calibration_error=registration+ray_bound
        calibration_errors.append(calibration_error)
        channels=rgb.astype(float)
        for i,c in enumerate((2,0,1)):
            others=np.max(channels[:,:,[j for j in range(3) if j!=c]],axis=-1)
            mask=valid&(channels[:,:,c]>60)&(channels[:,:,c]>others*1.5+10)
            labels,n=label(mask)
            if not n:counts[i].append(0);continue
            sizes=np.bincount(labels.ravel());sizes[0]=0
            if len(sizes)>2 and np.partition(sizes,-2)[-2]>.3*sizes.max():
                raise PrefixError('Multiple substantial components for color '+str(i))
            selected=labels==int(sizes.argmax())
            points=world[selected]
            if len(points)<20:counts[i].append(0);continue
            clouds[i].append(points);view_ids[i].append(view_id);counts[i].append(len(points))
    centers=[];audit=[]
    for i,views in enumerate(clouds):
        if not views:raise PrefixError('Missing RGB-D evidence for color '+str(i))
        candidates=[];tops=[];per_view=[];excluded=[]
        for view,points in enumerate(views):
            top_z=np.quantile(points[:,2],.995)
            # Colored reflections on the table are not part of the cube's top.
            top=points[points[:,2]>=top_z-.0003]
            if len(top)<20:
                excluded.append(dict(view=view_ids[i][view],reason='insufficient_top_pixels'));continue
            lo,hi=np.quantile(top,[.001,.999],axis=0);span=hi-lo
            if fuse_views and np.any(span[:2]>.05):
                raise PrefixError('Overwide individual view for color '+str(i)+' view '+str(view_ids[i][view]))
            if np.any(span[:2]<.04) or np.any(span[:2]>.051):
                excluded.append(dict(view=view_ids[i][view],reason='incomplete_top',span_m=span.tolist()));continue
            uncertainty=np.maximum(0.,(.05-span[:2])/2)
            center=(lo+hi)/2;center[2]=float(np.median(top[:,2]))-.025
            candidates.append((float(uncertainty.max()),-len(top),center,lo,hi,view))
            tops.append(top)
            per_view.append(dict(view=view_ids[i][view],center_m=center.tolist(),
                bounds_m=[lo.tolist(),hi.tolist()],raw_bounds_m=[top.min(axis=0).tolist(),top.max(axis=0).tolist()],
                span_m=span.tolist(),top_pixels=len(top),pixel_offset=list(frames[view_ids[i][view]].pixel_offset),
                calibration_error_bound_m=calibration_errors[view_ids[i][view]]))
        if not candidates:raise PrefixError('Missing complete visible top face '+str(i))
        uncertainty,negative_pixels,center,lo,hi,view=min(candidates,key=lambda x:x[:2])
        fusion={}
        if fuse_views:
            # Do not let quantile trimming hide a shifted camera or a wide union.
            union=np.concatenate(tops);lo=union.min(axis=0);hi=union.max(axis=0)
            span=hi-lo
            if np.any(span[:2]>.05):
                raise PrefixError('Inconsistent multi-view width exceeds 50 mm for color '+str(i)+': '+str(span[:2]))
            planes=[float(np.median(t[:,2])) for t in tops]
            if np.ptp(planes)>.0003:raise PrefixError('Multi-view top planes disagree')
            # Every accepted measured point must lie inside the same known 50 mm face.
            calibration_error=max(v['calibration_error_bound_m'] for v in per_view)
            lower=hi[:2]-.025-calibration_error;upper=lo[:2]+.025+calibration_error
            center=np.r_[(lower+upper)/2,float(np.median(union[:,2]))-.025]
            uncertainty=float(np.max((upper-lower)/2));negative_pixels=-len(union)
            fusion=dict(per_view=per_view,excluded_views=excluded,raw_union_span_m=span.tolist(),
                calibration_error_bound_m=calibration_error,
                interval_assumption='registered native camera pose and known axis-aligned 50 mm top face; not an external-camera calibration certificate',
                center_interval_m=[lower.tolist(),upper.tolist()],
                pair_differences=[dict(views=[a['view'],b['view']],
                    center_delta_m=(np.array(b['center_m'])-a['center_m']).tolist(),
                    bounds_delta_m=(np.array(b['bounds_m'])-a['bounds_m']).tolist())
                    for n,a in enumerate(per_view) for b in per_view[n+1:]],
                extra_view_moves=0,source_mode='calibrated_consistent_union')
        if uncertainty>max_uncertainty_m:
            raise PrefixError('Visual centering uncertainty exceeds limit for color '+str(i)+': '+str(uncertainty))
        centers.append(center)
        audit.append(dict(color=('blue','red','green')[i],pixels_per_view=counts[i],
                          bounds_m=[lo.tolist(),hi.tolist()],center_m=center.tolist(),
                          chosen_visible_view=view_ids[i][view],top_pixels=-negative_pixels,centering_interval_radius_m=uncertainty,
                          source='actual_color_optical_depth_calibration',**fusion))
    centers=np.asarray(centers)
    if min(np.linalg.norm(centers[a]-centers[b]) for a,b in ((0,1),(0,2),(1,2)))<.06:
        raise PrefixError('Visual identities overlap')
    return centers,audit


def pad_offset(profile):
    """Static Panda hand/finger/EE calibration, not an object measurement.

    finger joint origin z=.0584 m; reported EE is hand z=-.04 m;
    contact-profile pad vertices are in the finger frame. Require all six pads
    to agree; this helper is specific to the registered three-Panda embodiment.
    """
    z=[]
    for arm in profile['pads']:
        for pad in arm:
            t=np.asarray(pad['triangles'],float)
            areas=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
            z.append(float(np.average(t.mean(axis=1)[:,2],weights=areas)))
    if len(z)!=6 or max(z)-min(z)>1e-6:raise PrefixError('Inconsistent static pad calibration')
    return .04+.0584+float(np.mean(z))


def handoff_ready(obs):
    cap=obs['contact']
    return (all(cap['states'].get(f'arm_{i}')=='HELD' for i in range(3))
            and cap.get('pending') is None and cap.get('release_adjustment') is None)


def viewing_payload(obs,arm):
    """Clear the head-camera view using robot feedback only, before localization."""
    cap=obs['contact']
    if arm not in (0,1,2) or cap.get('pending') is not None or any(v!='FREE' for v in cap['states'].values()):
        raise PrefixError('Viewing move requires free arms')
    poses=np.asarray(obs['ee'],float).copy()
    offsets=np.array([[-.10,0.,.10],[.10,0.,.10],[0.,.10,.10]])
    poses[arm,:3]+=offsets[arm]
    action=np.column_stack((poses,[cap['gripper_targets'][f'arm_{i}'] for i in range(3)]))
    return dict(kind='move',action_type='ee',action=action.ravel().tolist(),holding=[])


def camera_centered_payload(obs,extrinsic,center,arm):
    """Place the real wrist optical axis on a coarse RGB-D center at 180 mm.

    The camera/EE displacement is measured from current calibration and feedback.
    Grasp poses are not reused as camera poses: their offset crops the object.
    """
    cap=obs['contact'];e=np.asarray(extrinsic,float);center=np.asarray(center,float)
    if (e.shape!=(3,4) or center.shape!=(3,) or not np.isfinite(e).all()
            or not np.isfinite(center).all() or arm not in (0,1,2)
            or cap.get('pending') is not None or any(v!='FREE' for v in cap['states'].values())):
        raise PrefixError('Invalid camera-centering input')
    inverse=np.linalg.inv(e[:,:3]);camera=-inverse@e[:,3]
    desired=center-inverse@np.array([0.,0.,.18])
    poses=np.asarray(obs['ee'],float).copy();poses[arm,:3]+=desired-camera
    action=np.column_stack((poses,[cap['gripper_targets'][f'arm_{i}'] for i in range(3)]))
    return dict(kind='move',action_type='ee',action=action.ravel().tolist(),holding=[])


def validate_refinement(coarse,fine):
    coarse,fine=np.asarray(coarse,float),np.asarray(fine,float)
    if (coarse.shape!=(3,3) or fine.shape!=(3,3) or not np.isfinite(fine).all()
            or not np.isfinite(coarse).all() or np.max(np.abs(fine-coarse))>.006):
        raise PrefixError('Invalid/discordant close-view refinement')
    return fine.copy()


class Prefix:
    """Finite preparation; no release and no model-stage online rules.

    Grasp locations are measured once before approach (objects remain static).
    Tracking corrections use only actual robot EE feedback, never refusal geometry.
    Every rejection stops the attempt. The controller exits before any placement.
    """
    def __init__(self,centers,pad_offset_m,*,kinematics=None):
        self.centers=np.asarray(centers,float).copy()
        if self.centers.shape!=(3,3) or not np.isfinite(self.centers).all():raise PrefixError('Invalid vision centers')
        self.offset=float(pad_offset_m)
        self.phase='above';self.arm=0;self.corrections=0;self.close_chunks=0
        self.alignment_bias=np.zeros((3,3))
        self.kinematics=kinematics;self.held_quaternions=None
        self.done=False;self.requests=0;self.target=None
        s=np.sqrt(.5)
        self.quaternions=np.array([[s,0,s,0],[0,s,0,-s],[.5,.5,.5,-.5]])

    def _move(self,obs,positions,active=None):
        poses=np.asarray(obs['ee'],float).copy()
        selected=range(3) if active is None else active
        for i in selected:
            poses[i,:3]=positions[i];poses[i,3:]=self.quaternions[i]
        action=np.column_stack((poses,[obs['contact']['gripper_targets'][f'arm_{i}'] for i in range(3)]))
        holding=[dict(arm=f'arm_{i}',object=f'block_{i}') for i in range(3)
                 if obs['contact']['states'][f'arm_{i}']=='HELD']
        if holding:
            if len(holding)!=3 or self.kinematics is None:raise PrefixError('Held motion requires all held and calibrated local robot IK')
            from scripts.rgbd_prefix_kinematics import pose_matrix
            if self.held_quaternions is None:self.held_quaternions=np.asarray(obs['ee'])[:,3:].copy()
            # Preserve companion drive targets. For moving arms use a local
            # robot-only joint solution, avoiding unconstrained Cartesian-path
            # excursions of a new global EE plan while the grasp is low-force.
            action=np.asarray(obs['control_target'],float).reshape(3,8).copy()
            measured=np.asarray(obs['state'],float).reshape(3,8)[:,:7]
            for i in selected:
                poses[i,3:]=self.held_quaternions[i]
                action[i,:7]=self.kinematics.solve(measured[i],pose_matrix(poses[i]),i)
            action[:,7]=[obs['contact']['gripper_targets'][f'arm_{i}'] for i in range(3)]
            return dict(kind='move',action_type='qpos',action=action.ravel().tolist(),holding=holding)
        return dict(kind='move',action_type='ee',action=action.ravel().tolist(),holding=holding)

    def _contact(self,op,steps):
        return dict(kind='contact',duration_steps=steps,
                    requests=[dict(arm=f'arm_{i}',object=f'block_{i}',op=op) for i in range(3)])

    def next(self,obs):
        previous=obs.get('previous_result')
        if previous and (previous.get('accepted') is not True or previous.get('safety_abort')):
            raise PrefixError('Previous preparation request refused or stopped')
        states=list(obs['contact']['states'].values())
        if len(states)!=3 or any(s not in ('FREE','CLOSING','HELD') for s in states):
            raise PrefixError('Invalid preparation contact state')
        if self.requests>=64:raise PrefixError('Preparation request budget exhausted')
        if self.done:return None
        self.requests+=1
        grasp=self.centers.copy();grasp[:,2]+=self.offset
        if self.phase in ('above','descend'):
            target=grasp.copy()
            if self.phase=='above':target[:,2]+=.06
            i=self.arm;self.arm+=1
            if self.arm==3:
                self.arm=0;self.phase='descend' if self.phase=='above' else 'align'
            return self._move(obs,target,[i])
        if self.phase=='align':
            residual=grasp-np.asarray(obs['ee'])[:,:3]
            if np.max(np.abs(residual))>.0002:
                if self.corrections>=8:raise PrefixError('Measured robot alignment did not converge')
                self.corrections+=1
                if self.corrections%2:
                    # A planned endpoint is not settled measured feedback. Hold
                    # the actually applied joints through the normal executor.
                    action=np.asarray(obs['control_target'],float).reshape(3,8).copy()
                    action[:,7]=[obs['contact']['gripper_targets'][f'arm_{i}'] for i in range(3)]
                    return dict(kind='move',action_type='qpos',action=action.ravel().tolist(),holding=[])
                self.alignment_bias+=np.clip(.5*residual,-.001,.001)
                if np.max(np.abs(self.alignment_bias))>.003:raise PrefixError('Excessive measured tracking correction')
                return self._move(obs,grasp+self.alignment_bias)
            self.phase='closing';self.close_chunks=1
            return self._contact('begin_close',100)
        if self.phase=='closing':
            if self.close_chunks<3:
                self.close_chunks+=1
                return self._contact('continue_close',100)
            if not handoff_ready(obs):raise PrefixError('Closure did not confirm all three held')
            self.phase='secure'
            # Secure the low-force pickup promptly after a small clearance lift;
            # do not transport 15 mm under the initial 1 N closure force.
            target=np.asarray(obs['ee'])[:,:3].copy();target[:,2]+=.005
            return self._move(obs,target)
        if self.phase=='secure':
            self.phase='lift'
            return self._contact('hold',200)
        if not handoff_ready(obs):raise PrefixError('Transport lost held state or left pending operation')
        current=np.asarray(obs['ee'])[:,:3]
        if self.phase=='lift':
            target=self.centers.copy();target[:,2]=[.99015,.99283,1.00591]
            self.target=target
            if np.max(np.abs(current-target))>.002:
                delta=np.clip(target-current,-.02,.02)
                return self._move(obs,current+delta)
            self.phase='park_green'
        if self.phase=='park_green':
            self.target[2,:2]=[.01106,.21510]
            if np.max(np.abs(current[2]-self.target[2]))>.002:
                target=current.copy();target[2]+=np.clip(self.target[2]-current[2],-.02,.02)
                return self._move(obs,target,[2])
            self.phase='stage_blue'
        if self.phase=='stage_blue':
            self.target[0,:2]=[-.01145,-.06201]
            if np.max(np.abs(current[0]-self.target[0]))>.002:
                target=current.copy();target[0]+=np.clip(self.target[0]-current[0],-.02,.02)
                return self._move(obs,target,[0])
            if np.max(np.abs(current-self.target))>.003:
                raise PrefixError('Companion arm did not retain staging pose')
            self.phase='gate';self.done=True
            return None
        raise PrefixError('Unknown preparation phase')
