"""Tri-arm execution contracts. Engineering sampling is not continuous proof."""
import time
import itertools
from fractions import Fraction
import xml.etree.ElementTree as ET
import numpy as np
from . import triarm_engineering as engineering
from . import triarm_continuous as continuous

SIDES = ('left', 'right', 'third')
TAGS = ('left', 'right', 'arm_2')


class JointLayout:
    def __init__(self, robot):
        self.entries=[]; self.indices={}; self.joints=[]; self.dimension=0
        seen=set()
        for side in SIDES:
            art=getattr(robot, side+'_entity')
            if id(art) in seen: continue
            seen.add(id(art)); joints=list(art.get_active_joints())
            names=[j.get_name() for j in joints]
            if len(names)!=len(set(names)): raise ValueError('Duplicate active joint names')
            q=np.asarray(art.get_qpos())
            if q.shape!=(len(joints),) or not np.isfinite(q).all(): raise ValueError('Unknown scalar joint layout')
            start=self.dimension; self.dimension+=len(joints)
            self.entries.append((art,names,slice(start,self.dimension)))
            self.joints.extend(joints)
            for i,name in enumerate(names): self.indices[(id(art),name)]=start+i

    def index(self, art, joint): return self.indices[(id(art),joint.get_name())]

    def measured(self):
        q=np.concatenate([np.asarray(art.get_qpos(),dtype=float) for art,_,_ in self.entries])
        if q.shape!=(self.dimension,) or not np.isfinite(q).all(): raise ValueError('Invalid measured state')
        return q

    def targets(self):
        values=[np.asarray(j.get_drive_target()) for j in self.joints]
        if any(v.shape!=(1,) or not np.isfinite(v).all() for v in values): raise ValueError('Invalid drive state')
        return np.array([v[0] for v in values],dtype=float)

    def native(self, index, value):
        dtype=np.asarray(self.joints[index].get_drive_target()).dtype
        with np.errstate(over='ignore',invalid='ignore'): value=float(np.asarray(value,dtype=dtype))
        if not np.isfinite(value): raise ValueError('Unrepresentable drive target')
        return value


def _frozen(value):
    result=np.array(value,dtype=float,copy=True)
    if not np.isfinite(result).all(): raise ValueError('Nonfinite controls')
    result.setflags(write=False); return result


def compile_controls(robot, control_seq):
    """Freeze exactly the command timing/epsilon/shorter-hold semantics; no writes."""
    layout=JointLayout(robot); current=layout.targets(); measured=layout.measured()
    streams=[]; count=0
    allowed={s+'_'+k for s in SIDES for k in ('arm','gripper')}
    if not isinstance(control_seq,dict) or set(control_seq)-allowed: raise ValueError('Unknown control stream')
    for side,tag in zip(SIDES,TAGS):
        art=getattr(robot,side+'_entity'); group=getattr(robot,side+'_arm_joints')
        arm=control_seq.get(side+'_arm'); grip=control_seq.get(side+'_gripper')
        if arm is not None:
            p=_frozen(arm['position']); v=_frozen(arm['velocity'])
            if p.ndim!=2 or p.shape[1]!=len(group) or len(p)==0 or v.shape!=p.shape: raise ValueError('Invalid arm sequence')
            mask=np.array(arm.get('update_mask',np.ones(len(p),dtype=bool)),copy=True)
            if mask.dtype!=np.dtype(bool) or mask.shape!=(len(p),) or not mask.any():
                raise ValueError('Invalid arm update mask')
            mask.setflags(write=False)
            arm=(p,v,mask,int(np.flatnonzero(mask)[-1])); count=max(count,len(p))
        if grip is not None:
            n=grip['num_step']; values=_frozen(grip['result']); eps=float(grip['per_step'])
            if type(n) is not int or n<1 or values.shape!=(n,) or not np.isfinite(eps): raise ValueError('Invalid gripper sequence')
            grip=(values,eps); count=max(count,n)
        streams.append((side,tag,art,group,arm,grip))
    if count>50000: raise ValueError('Oversized execution sequence')
    frames=[]; targets=[]
    for i in range(count):
        frame=dict(arms=[],grippers=[])
        for side,tag,art,group,arm,grip in streams:
            if arm is not None and i<len(arm[0]) and arm[2][i]:
                p,v=arm[0][i],arm[1][i]
                if i==arm[3]: v=_frozen(np.zeros_like(v))
                frame['arms'].append((tag,p,v))
                for joint,value in zip(group,p):
                    index=layout.index(art,joint); current[index]=layout.native(index,value)
            if grip is not None and i<len(grip[0]):
                value=float(np.clip(grip[0][i],0,1)); eps=grip[1]
                configured=getattr(robot,side+'_gripper'); scale=getattr(robot,side+'_gripper_scale')
                if not configured or len(scale)!=2 or not np.isfinite(scale).all() or scale[0]==scale[1]: raise ValueError('Unknown gripper mapping')
                first,mult,offset=configured[0]; base=current[layout.index(art,first)]
                # Match the existing left/right setters and third applied-target accessor.
                if side=='third':
                    if mult==0: raise ValueError('Noninvertible gripper base mapping')
                    base=(base-offset)/mult
                normalized=float(np.clip((base-scale[0])/(scale[1]-scale[0]),0,1))
                applied=value
                if (eps>0 and value-normalized>eps) or (eps<0 and value-normalized<eps): applied=normalized+eps
                physical=scale[0]+applied*(scale[1]-scale[0])
                for joint,m,o in configured:
                    index=layout.index(art,joint); current[index]=layout.native(index,physical*m+o)
                frame['grippers'].append((tag,value,eps))
        frame['arms']=tuple(frame['arms']); frame['grippers']=tuple(frame['grippers'])
        frames.append(frame); targets.append(current.copy())
    path=np.vstack([measured,*targets]) if targets else np.tile(measured,(2,1))
    return dict(layout=layout,path=_frozen(path),drive_targets=_frozen(targets),frames=tuple(frames))


def legacy_pair_controls(left_result, right_result):
    """Expand the original ratio-scheduled pair without resampling either arm.

Masks retain exactly which arm receives a command on each original physics
tick. Held rows describe the preflight geometry but do not send extra writes.
"""
    plans=[]
    for result in (left_result,right_result):
        if not isinstance(result,dict) or result.get('status')!='Success':
            raise ValueError('Both legacy arm plans must succeed')
        p=_frozen(result['position']);v=_frozen(result['velocity'])
        if p.ndim!=2 or not 0<len(p)<=50000 or v.shape!=p.shape:
            raise ValueError('Invalid legacy trajectory')
        plans.append((p,v))
    lp,lv=plans[0];rp,rv=plans[1];ln,rn=len(lp),len(rp)
    li=ri=0;left=[];right=[];left_v=[];right_v=[];left_mask=[];right_mask=[]
    while li<ln or ri<rn:
        send_left=li<ln and li/ln<=ri/rn
        if send_left:li+=1
        send_right=ri<rn and ri/rn<=li/ln
        if send_right:ri+=1
        if not send_left and not send_right:raise ValueError('Legacy schedule made no progress')
        left.append(lp[max(li-1,0)]);left_v.append(lv[max(li-1,0)]);left_mask.append(send_left)
        right.append(rp[max(ri-1,0)]);right_v.append(rv[max(ri-1,0)]);right_mask.append(send_right)
        if len(left)>50000:raise ValueError('Oversized legacy schedule')
    return dict(left_arm=dict(position=np.array(left),velocity=np.array(left_v),update_mask=np.array(left_mask)),
                right_arm=dict(position=np.array(right),velocity=np.array(right_v),update_mask=np.array(right_mask)))


def hold_measured(robot):
    """Freeze arms at measured feedback; retain applied grip force targets."""
    layout=JointLayout(robot); measured=layout.measured(); selected=[]; velocities=[]
    for side in SIDES:
        art=getattr(robot,side+'_entity')
        for joint in getattr(robot,side+'_arm_joints'):
            index=layout.index(art,joint); selected.append((joint,layout.native(index,measured[index])))
            velocities.append(joint)
        velocities.extend(joint for joint,_,_ in getattr(robot,side+'_gripper'))
    for joint,value in selected: joint.set_drive_target(value)
    for joint in velocities: joint.set_drive_velocity_target(0.)


def _self_collision_pairs(art, key, objects, art_keys):
    """Skip only direct neighbors and parts of the same fixed assembly.

    Fixed-link closure uses the live articulation, including geometry-free
    frames. It is local to one entity and never crosses a movable joint. No
    SRDF/default-pose ignore list is imported here.
    """
    names=[link.name for link in art.links]
    if not names or len(set(names))!=len(names):
        raise ValueError('Missing or duplicate articulation link identity')
    roots={name:name for name in names}; parents={}; adjacent=set()
    def root(name):
        while roots[name]!=name:
            roots[name]=roots[roots[name]]; name=roots[name]
        return name
    for joint in art.joints:
        child=joint.child_link.name
        if child not in roots: raise ValueError('Unknown child link')
        if joint.parent_link is None: continue
        parent=joint.parent_link.name
        if parent not in roots or child in parents or parent==child:
            raise ValueError('Invalid articulation link topology')
        kind=joint.type
        if kind not in ('fixed','prismatic','revolute','revolute_unwrapped'):
            raise ValueError('Unknown articulation joint kind')
        parents[child]=parent
        adjacent.add(frozenset((parent,child)))
        if kind=='fixed': roots[root(child)]=root(parent)
    for name in names:
        seen=set(); node=name
        while node in parents:
            if node in seen: raise ValueError('Cyclic articulation topology')
            seen.add(node); node=parents[node]
    geometry=sorted(n for n in names if key+'/'+n in objects)
    if any(art_keys.get(key+'/'+n)!=key for n in geometry):
        raise ValueError('Collision geometry entity mismatch')
    return [(key+'/'+a,key+'/'+b) for a,b in itertools.combinations(geometry,2)
            if root(a)!=root(b) and frozenset((a,b)) not in adjacent]


def _scene_scope(task, objects, art_keys):
    from mplib.sapien_utils.conversion import convert_object_name
    groups={}; entities={}
    for side in SIDES:
        art=getattr(task.robot,side+'_entity'); key=convert_object_name(art)
        if key in entities and entities[key] is not art:
            raise ValueError('Duplicate articulation identity')
        entities[key]=art
        names={getattr(task.robot,side+'_arm_joints')[0].child_link.name}
        while True:
            expanded=names|{j.child_link.name for j in art.joints if j.parent_link is not None and j.parent_link.name in names}
            if expanded==names: break
            names=expanded
        groups[side]=sorted(key+'/'+n for n in names if key+'/'+n in objects)
        if not groups[side]: raise ValueError('Missing arm collision geometry')
    pairs=[]
    # Include fixed bases in cross-robot checks. A mounting part of one robot
    # must not disappear from another robot's obstacle scope.
    geometry={key:sorted(n for n in objects if art_keys.get(n)==key) for key in entities}
    for a,b in itertools.combinations(entities,2):
        pairs.extend(itertools.product(geometry[a],geometry[b]))
    for key,art in entities.items():
        pairs.extend(_self_collision_pairs(art,key,objects,art_keys))
    environment=sorted(k for k in objects if k not in art_keys)
    if not environment: raise ValueError('Missing environment collision geometry')
    # Environment obstacles apply to every robot shape, including fixed bases
    # and mounting links outside the first movable joint's descendant group.
    pairs.extend(itertools.product(sorted(set(sum(geometry.values(),[]))),environment))
    contact=getattr(task,'_triarm_contact',None)
    if contact is not None:pairs=contact.extra_pairs(objects,pairs)
    return pairs


def _live_objects(task, remaining):
    """Read actual shapes/poses; reuse only content-validated geometry construction."""
    from .triarm_shape_conversion import ShapeConverter
    from mplib.sapien_utils.conversion import convert_object_name
    from sapien.physx import PhysxRigidBaseComponent
    objects={}; art_keys={}; components=[]
    cached=getattr(task,'_runtime_shape_converter',None)
    if cached is None or cached[0] is not task.scene:
        cached=(task.scene,ShapeConverter());task._runtime_shape_converter=cached
    converter=cached[1]
    expected={convert_object_name(getattr(task.robot,s+'_entity')) for s in SIDES}
    arts=list(task.scene.get_all_articulations())
    if {convert_object_name(a) for a in arts}!=expected: raise ValueError('Unverified articulation scope')
    for art in arts:
        key=convert_object_name(art)
        for link in art.links:
            remaining();components.append(link);obj=converter.convert(link,remaining)
            if obj is not None: objects[key+'/'+link.name]=obj; art_keys[key+'/'+link.name]=key
    for actor in task.scene.get_all_actors():
        remaining(); body=actor.find_component_by_type(PhysxRigidBaseComponent)
        if body is None or not body.collision_shapes: continue
        key=convert_object_name(actor)
        if key in objects: raise ValueError('Duplicate collision object')
        components.append(body);objects[key]=converter.convert(body,remaining)
    converter.retain(components)
    return objects,art_keys


def check_current(task):
    """Per-physics sample of actual geometry; fail closed on a late/unknown result."""
    started=time.monotonic()
    def remaining():
        left=.1-(time.monotonic()-started)
        if left<=0: raise TimeoutError('Runtime collision query deadline exhausted')
        return left
    try:
        objects,art_keys=_live_objects(task,remaining)
        pairs=_scene_scope(task,objects,art_keys)
        # Only reuse validated geometry/bounds. Scope and full geometry content
        # are read anew; no collision answer survives a physics sample.
        cached=getattr(task,'_runtime_collision_geometry',None)
        scope=tuple(pairs)
        if cached is None or cached[0] is not task.scene or cached[1]!=scope:
            probe=engineering.FclSampleWorld(objects,pairs,remaining)
            task._runtime_collision_geometry=(task.scene,scope,probe)
        else:
            probe=cached[2]
        probe._cache.clear()
        probe.native_queries=0
        probe.broadphase_pairs=0
        answer=probe.check(objects,remaining)
        contact=getattr(task,'_triarm_contact',None)
        if contact is not None:answer=contact.classify_current(answer)
        remaining()
        return dict(accepted=not answer['collisions'],reason='COLLISION' if answer['collisions'] else 'CURRENT_STATE_CHECK_PASSED',
                    warnings=answer['warnings'],collision=answer['collisions'][:1],pair_count=len(pairs),elapsed_s=time.monotonic()-started)
    except Exception as error:
        task._runtime_collision_geometry=None
        return dict(accepted=False,reason='WORLD_UNVERIFIED',detail=str(error),elapsed_s=time.monotonic()-started)


def check_controls(task, control_seq, *, timeout_s=15.):
    """Compile and check all commands under the existing shared 15 second bound."""
    compiled=None
    def prepare(remaining):
        nonlocal compiled
        from mplib.sapien_utils import SapienPlanningWorld
        from mplib.sapien_utils.conversion import convert_object_name
        from mplib.sapien_utils.urdf_exporter import export_kinematic_chain_urdf
        remaining(); compiled=compile_controls(task.robot,control_seq); remaining()
        layout=compiled['layout']; path=compiled['path']
        world=SapienPlanningWorld(task.scene,[task.robot.left_entity]); remaining()
        objects,art_keys=_live_objects(task,remaining)
        pairs=_scene_scope(task,objects,art_keys)
        contact=getattr(task,'_triarm_contact',None)
        contact_context=[] if contact is None else contact.shadow_context(objects)
        models={}; entries={}; joints={}
        for art,names,slot in layout.entries:
            key=convert_object_name(art); model=world.get_articulation(key)
            if list(model.get_user_joint_names())!=names: raise ValueError('Shadow joint order mismatch')
            models[key]=model; entries[key]=slot
            joints[key]={j.find('child').get('link'):j for j in ET.fromstring(export_kinematic_chain_urdf(art)).findall('joint')}
            for obj in model.get_fcl_model().get_collision_objects(): objects[key+'/'+obj.name]=obj
        by_link={};chains={};link_radii={}
        for key,obj in objects.items():
            remaining()
            if key not in art_keys: by_link[key]=np.zeros(layout.dimension); continue
            radii=[]
            for shape,pose in zip(obj.shapes,obj.shape_poses):
                vertices,_,_=engineering._db._fcl_shape_snapshot(shape); matrix=pose.to_transformation_matrix()
                radii.append(max(sum(abs(sum(Fraction(float(matrix[i,j]))*Fraction(float(v[j])) for j in range(3))+Fraction(float(matrix[i,3]))) for i in range(3)) for v in vertices))
            radius=continuous._up(max(radii)); artkey=art_keys[key]
            names=models[artkey].get_user_joint_names(); chain=[]; link=obj.name; visited=set()
            while link in joints[artkey]:
                if link in visited: raise ValueError('Cyclic shadow chain')
                visited.add(link); joint=joints[artkey][link]; kind=joint.get('type')
                if kind=='continuous': kind='revolute'
                origin=joint.find('origin'); xyz=[0.,0.,0.] if origin is None else list(map(float,origin.get('xyz','0 0 0').split()))
                row=dict(kind=kind,parent=xyz,child=[0.,0.,0.])
                if kind!='fixed':
                    axis=joint.find('axis')
                    if axis is None or axis.get('xyz')!='1 0 0': raise ValueError('Unknown shadow joint axis')
                    row['index']=entries[artkey].start+names.index(joint.get('name'))
                    if kind=='prismatic': row['extent']=float(np.max(np.abs(path[:,row['index']])))
                chain.append(row); link=joint.find('parent').get('link')
            by_link[key]=continuous.chain_motion_coefficients(chain,radius,layout.dimension)
            chains[key]=chain;link_radii[key]=radius
        for item in contact_context:
            if not item['carried']:continue
            e=item['entry'];obj=objects[e['key']];radii=[]
            for shape,pose in zip(obj.shapes,obj.shape_poses):
                vertices,_,_=engineering._db._fcl_shape_snapshot(shape);matrix=pose.to_transformation_matrix()
                radii.append(max(sum(abs(sum(Fraction(float(matrix[i,j]))*Fraction(float(v[j])) for j in range(3))+Fraction(float(matrix[i,3]))) for i in range(3)) for v in vertices))
            offset=sum(abs(Fraction(float(x))) for x in item['relative'][:3,3])
            radius=continuous._up(Fraction(float(link_radii[e['anchor_key']]))+offset+max(radii))
            by_link[e['key']]=continuous.chain_motion_coefficients(chains[e['anchor_key']],radius,layout.dimension)
        coeff={p:np.array([continuous._up(Fraction(float(a))+Fraction(float(b))) for a,b in zip(by_link[p[0]],by_link[p[1]])]) for p in pairs}
        probe=engineering.FclSampleWorld(objects,pairs,remaining)
        def query(q,remaining):
            for key,model in models.items():
                model.set_qpos(q[entries[key]],full=True)
                for obj in model.get_fcl_model().get_collision_objects(): objects[key+'/'+obj.name]=obj
            if contact is not None:contact.update_shadow(contact_context,objects)
            answer=probe.check(objects,remaining)
            if contact is not None:answer=contact.classify_shadow(contact_context,objects,answer)
            return answer
        version=(id(task.scene),getattr(task,'_sim_step',0))
        return dict(path=path,pairs=pairs,collision_query=query,motion_coefficients=coeff,snapshot_version=version,expected_version=version)
    answer=engineering.check_prepared_samples(prepare,timeout_s=timeout_s)
    return (compiled if answer['accepted'] else None),answer


class ExecutionStopped(RuntimeError):
    pass


class ExecutionGuard:
    def __init__(self, task, *, current_query=check_current, preflight_query=check_controls):
        self.task=task; self.current_query=current_query; self.preflight_query=preflight_query

    def abort(self, stage, result):
        task=self.task
        previous=getattr(task,'last_action_result',None)
        if getattr(task,'safety_abort',False) and isinstance(previous,dict) and previous.get('safety_abort') is True:
            contexts=previous.setdefault('contexts',[])
            if len(contexts)<8:
                contexts.append(dict(stage=stage,reason=result.get('reason'),detail=result.get('detail')))
            return False
        task.safety_abort=True; task.eval_success=False; task.plan_success=False
        task.last_action_result=dict(success=False,stage=stage,safety_abort=True,**{k:v for k,v in result.items() if k not in ('success','stage','safety_abort')})
        contact=getattr(task,'_triarm_contact',None)
        if contact is not None:contact.fault(result.get('reason','Execution stopped'))
        try: hold_measured(task.robot)
        except Exception as error: task.last_action_result['hold_error']=str(error)
        try: task.robot.stop_motion()
        except Exception as error: task.last_action_result['velocity_stop_error']=str(error)
        return False

    def check(self, stage):
        if getattr(self.task,'safety_abort',False): return False
        try: result=self.current_query(self.task)
        except Exception as error: result=dict(accepted=False,reason='WORLD_UNVERIFIED',detail=str(error))
        self.task.last_collision_check=dict(stage=stage,**result)
        if result.get('accepted') is not True: return self.abort(stage,result)
        return True

    def prepare(self, control_seq):
        if not self.check('before_action'): return None
        try: compiled,result=self.preflight_query(self.task,control_seq)
        except Exception as error: compiled=None; result=dict(accepted=False,reason='WORLD_UNVERIFIED',detail=str(error))
        self.task.last_action_result=dict(success=False,stage='preflight',safety_abort=False,**result)
        if compiled is None or result.get('accepted') is not True:
            contact=getattr(self.task,'_triarm_contact',None)
            if contact is not None and contact.active_entries():self.abort('preflight',result)
            return None
        return compiled

    def verify_drives(self, compiled, index):
        try:
            if not np.array_equal(compiled['layout'].targets(),compiled['drive_targets'][index]):
                return self.abort('before_step',dict(accepted=False,reason='COMMAND_MISMATCH'))
        except Exception as error: return self.abort('before_step',dict(accepted=False,reason='WORLD_UNVERIFIED',detail=str(error)))
        return True
