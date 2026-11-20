"""Isolated stage-1 cube candidate. No production task is deployed."""
import sys,copy,json,itertools
from pathlib import Path
import numpy as np
import transforms3d as t3d
from .cube_scene import CubeProbe as OriginalProbe, safe
from envs.utils import ArmTag,transforms
from envs.robot.triarm_contact import ContactController,_matrix
from envs.robot.triarm_execution import check_controls,_live_objects
from envs.robot.triarm_engineering import _db
from .cube_geometry import fit_grasp,panda_grasp_rotations

class CubeContactController(ContactController):
    """Same third-arm descent contract, but native cube local Z is upright."""
    def prepare_action(self,action):
        operation=action.args.get('_controlled_contact');item=self.operations.get(operation)
        if item is None or item[0]!='descent' or item[1]['index']!=2:
            return super().prepare_action(action)
        _,e,generation,deadline=item;self._entry(e['entity'],e['arm'])
        r=self.book.record(e['entity'])
        if (self.active_action is not None or r is None or r.state!='HELD' or r.generation!=generation
                or e['support'].kind!='placement' or self.task._sim_step>deadline
                or action.action!='move' or action.arm_tag.canonical!=e['arm']):
            raise ValueError('Invalid measured cube placement descent operation')
        target=self._descent_targets.pop(operation,None)
        if target is None:raise ValueError('Replayed placement descent resolution')
        matrix=_matrix(e['actor'])
        if not np.isfinite(matrix).all() or matrix[2,2]<=.98:
            raise ValueError('Held cube is not upright enough for translation-only placement')
        pose=np.asarray(self.task.get_arm_pose(ArmTag(e['arm'])),dtype=float)
        if pose.shape!=(7,) or not np.isfinite(pose).all():raise ValueError('Invalid measured descent pose')
        pose=pose.copy();corners=self._corners(e,matrix)
        pose[:2]+=target[:2]-matrix[:2,3]
        pose[2]+=e['support'].height-float(corners[:,2].min())
        result=copy.copy(action);result.target_pose=list(pose);result.args=dict(action.args)
        self._prepared_descents.add(operation);self._resolved_descent_poses[operation]=list(pose)
        self.events.append(dict(step=self.task._sim_step,event='fresh_descent',arm=e['arm'],target_pose=list(pose)))
        return result

class CubeProbe(OriginalProbe):
    UPRIGHT=(1.,0.,0.,0.)
    def setup_demo(self,**kwargs):
        super().setup_demo(**kwargs)
        # No actions or leases exist yet; use the task-local coordinate adapter.
        self._triarm_contact=CubeContactController(self,self._contact_profile)
        self.candidate_evidence=[]

    def get_place_pose(self,actor,arm_tag,target_pose,functional_point_id=None,
                       constrain='free',pre_dis=0.,pre_dis_axis='grasp',**kwargs):
        if functional_point_id is not None or constrain!='free' or pre_dis_axis!=[0.,0.,-1.]:
            raise ValueError('Cube stage1 supports only registered vertical table placement')
        target=np.asarray(target_pose,dtype=float)
        if target.shape!=(7,) or not np.isfinite(target).all() or not np.allclose(target[3:],[1,0,0,0]):
            raise ValueError('Cube placement requires world-aligned target')
        current=actor.get_pose().to_transformation_matrix()
        desired=transforms._toPose(transforms.get_place_pose(actor.get_pose(),target.tolist(),
                        constrain='free',z_transform=False)).to_transformation_matrix()
        ee=transforms._toPose(self.get_arm_pose(arm_tag)).to_transformation_matrix()
        placed=desired@np.linalg.inv(current)@ee
        placed[2,3]+=pre_dis
        return [*placed[:3,3],*t3d.quaternions.mat2quat(placed[:3,:3])]

    def _loaded_geometry(self,actor,arm):
        e=self._triarm_contact._entry(actor,arm.canonical)
        objects,_=_live_objects(self,lambda:15.)
        ee=transforms._toPose(self.get_arm_pose(arm)).to_transformation_matrix()
        inv=np.linalg.inv(ee);verts=[];centers=[]
        for j,key in enumerate(e['finger_keys']):
            for shape in objects[key].shapes:
                v,t,kind=_db._fcl_shape_snapshot(shape)
                if kind=='halfspace':raise ValueError('Unbounded finger geometry')
                world=np.asarray(v)@t[:3,:3].T+t[:3,3]
                verts.append(world@inv[:3,:3].T+inv[:3,3])
            pad=self._contact_profile['pads'][e['index']][j]
            # Use actual approved inner surfaces, from the bound Panda mesh.
            if 'triangles' in pad:
                triangles=np.asarray(pad['triangles'])
                areas=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
                center=np.average(triangles.mean(1),axis=0,weights=areas)
            else:
                center=(np.asarray(pad['lower'])+pad['upper'])/2
                center[pad['axis']]=pad['surface']
            t=inv@_matrix(e['fingers'][j].entity)
            centers.append(t[:3,:3]@center+t[:3,3])
        return np.concatenate(verts),np.asarray(centers)

    def _fit_cube_grasp(self,actor,arm,rotation,vertices,pads):
        return fit_grasp(actor.get_pose().p,rotation,vertices,pads,.740+self.table_z_bias)

    def choose_grasp_pose(self,actor,arm_tag,pre_dis=.1,target_dis=0.,contact_point_id=None):
        arm=ArmTag(arm_tag);side={'arm_0':'left','arm_1':'right','arm_2':'third'}[arm.canonical]
        if not np.isfinite([pre_dis,target_dis]).all() or pre_dis<=0 or target_dis!=0:
            raise ValueError('Cube candidate requires explicit positive approach and fitted grasp')
        entity=getattr(self.robot,side+'_entity');names=[j.get_name() for j in entity.get_active_joints()]
        indices=[names.index(n) for n in getattr(self.robot,side+'_arm_joints_name')]
        initial=entity.get_qpos().copy();plan=getattr(self.robot,side+'_plan_path')
        vertices,pads=self._loaded_geometry(actor,arm)
        # One measured geometry fitter and planner path for all three Pandas.
        # A cube has four equivalent side faces; the base yaw orders wrist candidates.
        base=entity.get_root_pose().to_transformation_matrix()
        yaw=float(np.arctan2(base[1,0],base[0,0]))
        for cid in [0]:
            for tilt,r in enumerate(panda_grasp_rotations(yaw)):
                row=dict(arm=arm.canonical,contact=cid,tilt=tilt,accepted=False)
                self.candidate_evidence.append(row)
                def emit():
                    print('CUBE_CANDIDATE',json.dumps(safe(row)),flush=True)
                    if hasattr(self,'probe_output'):
                        (self.probe_output/'candidates.json').write_text(json.dumps(safe(self.candidate_evidence),indent=2))
                try:xyz,geometry=self._fit_cube_grasp(actor,arm,r,vertices,pads)
                except ValueError as exc:row['geometry_error']=str(exc);emit();continue
                grasp=np.r_[xyz,t3d.quaternions.mat2quat(r)];pre=grasp.copy();pre[:3]-=pre_dis*r[:,0]
                lift=grasp.copy();lift[2]+=.10
                row.update(geometry=geometry,pre=pre,grasp=grasp)
                paths=[];q=initial.copy()
                for label,goal,constraint in [('approach',pre,None),('descent',grasp,[1,1,1,0,0,0]),('lift_empty',lift,None)]:
                    result=plan(goal.tolist(),constraint_pose=constraint,last_qpos=q)
                    row[label+'_planner']=result['status']
                    if result['status']!='Success':break
                    path=np.asarray(result['position'])
                    if path.ndim!=2 or not len(path) or path.shape[1]!=len(indices) or not np.isfinite(path).all():
                        raise ValueError('Invalid planner output')
                    paths.append(result);q[indices]=path[-1]
                else:
                    combined=dict(status='Success',position=np.concatenate([p['position'] for p in paths]),
                                  velocity=np.concatenate([p['velocity'] for p in paths]))
                    # This includes the initial connection, every segment and all scene pairs.
                    # Empty-hand lift is only a feasibility check; held execution is checked again.
                    _,answer=check_controls(self,{side+'_arm':combined})
                    row['full_scene_check']=answer
                    if answer['accepted']:
                        row['accepted']=True;emit()
                        if not hasattr(self,'_sort_grasp_selection'):self._sort_grasp_selection=[]
                        self._sort_grasp_selection.append(dict(arm=arm.canonical,contact=cid,tilt=tilt,geometry=geometry))
                        return pre.tolist(),grasp.tolist()
                emit()
        self.plan_success=False
        raise RuntimeError('No full-scene-safe fitted cube grasp for '+arm.canonical)
