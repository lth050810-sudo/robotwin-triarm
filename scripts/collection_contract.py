"""Validated trajectory handoff; old data is never modified in place."""
from copy import deepcopy
import numpy as np

def replay_arguments(args,trajectory):
    if not isinstance(trajectory,dict):raise ValueError('Trajectory cache must be a mapping')
    panda_contract=None
    if (args.get('task_name')=='stack_blocks_triarm' or args.get('panda_stack_collection_v1')
            or 'panda_stack_v1' in trajectory):
        from envs.task_support.stack_blocks_triarm.collection_contract import validate_contract
        from envs.task_support.stack_blocks_triarm.collection_runtime import runtime_manifest
        panda_contract=validate_contract(args,trajectory,runtime=runtime_manifest())
    tri=args.get('robot_mode','dual_arm')=='tri_arm'
    if args.get('embodiment_name')=='franka_panda_triarm':
        from scripts.robot_identity import validate_metadata
        expected=validate_metadata(args.get('robot_metadata'))
        if trajectory.get('robot_metadata')!=expected:
            raise ValueError('Panda replay requires exact robot/config/asset identity; old caches are read-only')
    sides=('left','right','third') if tri else ('left','right')
    dims=args.get('arm_joint_dims')
    if not isinstance(dims,(list,tuple)) or len(dims)!=len(sides):raise ValueError('Missing arm dimensions for replay')
    marker=trajectory.get('parallel_sort_v1')
    if bool(args.get('parallel_sort',False)) != ('parallel_sort_v1' in trajectory):
        raise ValueError('Parallel cache requires explicit matching expert mode')
    if 'parallel_sort_v1' in trajectory:
        if not isinstance(marker,dict) or set(marker)!={'schedules'} or not isinstance(marker['schedules'],list):
            raise ValueError('Invalid parallel schedule cache')
        for row in marker['schedules']:
            if not isinstance(row,dict) or set(row)!={'phase','delays'} or not isinstance(row['phase'],str) or not isinstance(row['delays'],dict):
                raise ValueError('Invalid cached schedule row')
            if len(row['delays'])>1 or any(k not in ('left','right','third') or type(v) is not int or v not in (62,125,250,500) for k,v in row['delays'].items()):
                raise ValueError('Invalid cached delay')
    result=deepcopy(args);result['need_plan']=False
    if panda_contract is not None:result['panda_stack_v1']=panda_contract
    result.pop('parallel_sort_v1',None)
    if marker is not None:result['parallel_sort_v1']=deepcopy(marker)
    for side,dim in zip(sides,dims):
        key=side+'_joint_path';paths=trajectory.get(key)
        if not isinstance(paths,list):raise ValueError('Missing or invalid '+key)
        for index,plan in enumerate(paths):
            if not isinstance(plan,dict) or plan.get('status')!='Success':raise ValueError(f'Unsuccessful cache {key}[{index}]')
            if 'update_mask' in plan or (tri and set(plan)!={'status','position','velocity'}):raise ValueError('Unexpected executable cache fields')
            try:pos=np.asarray(plan['position'],dtype=float);vel=np.asarray(plan['velocity'],dtype=float)
            except (KeyError,TypeError,ValueError) as error:raise ValueError('Invalid cache arrays') from error
            if pos.ndim!=2 or pos.shape[1]!=dim or len(pos)==0 or vel.shape!=pos.shape or not np.isfinite(pos).all() or not np.isfinite(vel).all():
                raise ValueError(f'Invalid cache shape or values: {key}[{index}]')
        result[key]=deepcopy(paths)
    if not tri:result.pop('third_joint_path',None)
    return result

def verify_replay_consumed(task):
    if task.need_plan is not False:raise ValueError('Expected cached replay, got planning')
    sides=('left','right','third') if getattr(task,'robot_mode','dual_arm')=='tri_arm' else ('left','right')
    for side in sides:
        count=getattr(task,side+'_cnt');length=len(getattr(task,side+'_joint_path'))
        if type(count) is not int or count!=length:raise ValueError(f'{side} cache consumed {count}/{length}')
    journal=getattr(task,'_collection_journal',None)
    if journal is not None:journal.assert_finished()

def contact_summary(task):
    if getattr(task,'safety_abort',False):raise ValueError('Safety-aborted episode cannot be accepted')
    contact=getattr(task,'_triarm_contact',None)
    if contact is None:return None
    if contact.book.failure is not None or contact.active_entries():raise ValueError('Unfinished or faulted contact lifecycle')
    events=deepcopy(contact.events);completed=[]
    for arm in ('arm_0','arm_1','arm_2'):
        relevant=[e for e in events if e.get('arm')==arm and e.get('event') in ('HELD','FREE')]
        if [e['event'] for e in relevant]!=['HELD','FREE'] or relevant[1]['step']<=relevant[0]['step']:
            raise ValueError('Missing or unordered grasp/release: '+arm)
        completed.append(arm)
    result=dict(completed_arms=completed,events=events)
    if getattr(task,'parallel_sort',False):result['parallel']=task.parallel_summary()
    return result
