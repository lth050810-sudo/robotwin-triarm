"""Privileged, read-only expert geometry. Never imported by learner adapters."""
from copy import deepcopy
import math
import numpy as np


def annotate_final_descent(script):
    result=deepcopy(script);proof=[]
    for pos,packet in enumerate(result):
        requests=packet.get('requests',[]) if packet.get('kind')=='contact' else []
        releases=[r for r in requests if r.get('op')=='begin_release']
        if not releases:continue
        index=len(proof);arm=f'arm_{index}';support='table' if index==0 else f'block_{index-1}'
        if (index>=3 or len(requests)!=1 or releases!=[dict(op='begin_release',arm=arm,
                object=f'block_{index}',support=support)] or pos==0):
            raise ValueError('Ambiguous final descent release boundary')
        move=result[pos-1]
        if (move.get('kind')!='move' or not move.get('label','').startswith(f'place_{index}:')
                or index not in move.get('support_arms',[]) or '_teacher_final_descent' in move):
            raise ValueError('Missing final nominal descent before release')
        move['_teacher_final_descent']=index
        proof.append(dict(index=index,position=pos-1,label=move['label'],release_label=packet['label']))
    if len(proof)!=3:raise ValueError('Require exactly three ordered final descent boundaries')
    return result,proof


def _entity(value):return getattr(value,'actor',value)


def _corners(task,entity):
    matrix=np.asarray(entity.pose.to_transformation_matrix(),dtype=float)
    lo=np.asarray(task.LOCAL_MIN,dtype=float);hi=np.asarray(task.LOCAL_MAX,dtype=float)
    if (matrix.shape!=(4,4) or lo.shape!=(3,) or hi.shape!=(3,)
            or not np.isfinite(np.r_[matrix.ravel(),lo,hi]).all() or np.any(lo>=hi)):
        raise ValueError('Invalid live cube geometry')
    local=np.asarray([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
    return local@matrix[:3,:3].T+matrix[:3,3],matrix


class TeacherGeometry:
    """Reads a current, already validated placement lease without refreshing it."""
    def __init__(self,task,session):
        self.task=task;self.session=session;self.controller=task._triarm_contact
        self.scene=task.scene;self.episode=task.ep_num;self.generation=session.generation

    def read(self,index,obs):
        if type(index) is not int or index not in range(3):raise ValueError('Invalid placing arm')
        t=self.task;s=self.session;c=self.controller
        if (s.task is not t or s.closed or s.pending is None or t._triarm_contact is not c
                or t.scene is not self.scene or t.ep_num!=self.episode or c.closed
                or c.episode_generation!=self.generation or s.generation!=self.generation
                or t.safety_abort or c.pending is not None or c.release_adjustment is not None
                or c.book.failure is not None or c.book.scene is not t.scene or c.book.episode!=t.ep_num):
            raise ValueError('Stale or faulted teacher geometry context')
        pending,cap=s.pending
        if (cap['episode_generation']!=self.generation or cap['next_sequence']!=c.sequence
                or t._sim_step!=obs['sim_step'] or abs(t._sim_time-obs['sim_time'])>1e-9
                or abs(float(t.scene.get_timestep())-obs['physics_dt'])>1e-12):
            raise ValueError('Stale geometry observation clock or sequence')
        for key in ('sim_step','sim_time','physics_dt','ee','state','control_target','contact','previous_result','goal_xy_m'):
            if obs.get(key)!=pending.get(key):raise ValueError('Geometry requires unchanged pending observation')
        previous=obs.get('previous_result') or {}
        if previous.get('accepted') is not True or previous.get('safety_abort'):
            raise ValueError('Geometry requires previous accepted public action')
        arm=f'arm_{index}';actor=getattr(t,f'block_{index}');entity=_entity(actor)
        support_entity=_entity(t.table) if index==0 else _entity(getattr(t,f'block_{index-1}'))
        entry=c.entries.get(id(entity));actors=t.scene.get_all_actors()
        if (entry is None or entry.get('entity') is not entity or _entity(entry.get('actor')) is not entity
                or entry.get('arm')!=arm or entry.get('index')!=index
                or not any(a is entity for a in actors) or not any(a is support_entity for a in actors)):
            raise ValueError('Geometry actor or arm identity mismatch')
        record=entry.get('record');support=entry.get('support');sample=entry.get('last_support_sample') or {}
        if (record is None or c.book._records.get(id(entity)) is not record or record.actor is not entity
                or record.arm!=arm or record.state!='HELD' or obs['contact']['states'].get(arm)!='HELD'
                or record.last_step!=t._sim_step or entry.get('last_step')!=t._sim_step
                or support is None or support.kind!='placement' or support.revoked
                or support.surface is not support_entity or sample.get('step')!=t._sim_step
                or (index>0 and c.book._records.get(id(support_entity)) is not None)):
            raise ValueError('Missing live held record or validated placement support')
        corners,object_matrix=_corners(t,entity);bottom=float(corners[:,2].min())
        support_matrix=None
        if index==0:height=.740+t.table_z_bias
        else:
            lower,support_matrix=_corners(t,support_entity);height=float(lower[:,2].max())
        values=[bottom,height,support.height,sample.get('bottom_m',float('nan')),sample.get('height_m',float('nan'))]
        if (not all(math.isfinite(x) for x in values) or abs(height-support.height)>1e-9
                or abs(sample['height_m']-support.height)>1e-9 or abs(sample['bottom_m']-bottom)>1e-9):
            raise ValueError('Live geometry differs from validated current support sample')
        return dict(index=index,arm=arm,object=f'block_{index}',support='table' if index==0 else f'block_{index-1}',
                    sim_step=t._sim_step,sim_time=t._sim_time,episode=t.ep_num,episode_generation=self.generation,
                    sequence=c.sequence,request_index=s.index,record_generation=record.generation,
                    bottom_m=bottom,height_m=float(support.height),gap_m=bottom-float(support.height),
                    object_matrix=object_matrix.tolist(),support_matrix=None if support_matrix is None else support_matrix.tolist(),
                    source='read_only_current_validated_placement_lease')


def final_descent(index,obs,snapshot):
    """Preserve measured poses except one downward Z target; native guards decide."""
    if (type(index) is not int or index not in range(3) or snapshot['index']!=index
            or snapshot['arm']!=f'arm_{index}' or snapshot['object']!=f'block_{index}'
            or snapshot['support']!=('table' if index==0 else f'block_{index-1}')
            or snapshot['sim_step']!=obs['sim_step'] or abs(snapshot['sim_time']-obs['sim_time'])>1e-9):
        raise ValueError('Final descent geometry identity or clock mismatch')
    gap=float(snapshot['gap_m'])
    if not math.isfinite(gap) or not -.001<=gap<=.03:raise ValueError('Outside nominal teacher geometry envelope')
    poses=np.asarray(obs['ee'],dtype=float);targets=np.asarray(obs['control_target'],dtype=float)
    if (poses.shape!=(3,7) or targets.shape!=(24,) or not np.isfinite(poses).all()
            or not np.isfinite(targets).all() or np.any(np.linalg.norm(poses[:,3:],axis=1)<1e-8)):
        raise ValueError('Invalid public measured EE poses or targets')
    poses=poses.copy();descent=max(0.,gap-.0002);poses[index,2]-=descent
    action=[]
    for i in range(3):action.extend(poses[i].tolist()+[float(targets[8*i+7])])
    audit=dict(snapshot=deepcopy(snapshot),clearance_m=.0002,descent_m=descent,
               rule='current measured EE Z minus max(0, current cube-bottom/support gap minus 0.0002m)',
               target_pose=poses[index].tolist())
    return dict(kind='move',action_type='ee',action=action,holding=[]),audit
