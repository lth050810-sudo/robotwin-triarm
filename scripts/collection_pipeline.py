"""Opt-in fixed-seed collection with exclusive output and checked publication."""
from copy import deepcopy
from pathlib import Path
import hashlib,json,os,time,traceback
from scripts.collection_contract import replay_arguments,verify_replay_consumed,contact_summary
from scripts.collection_validation import validate_episode,verify_against_cache

def _json(value):
    if hasattr(value,'tolist'):return value.tolist()
    if isinstance(value,Path):return str(value)
    raise TypeError('Unsupported evidence value '+type(value).__name__)

def _write(path,value):
    # All paths are inside a directory exclusively reserved by this invocation.
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False,default=_json)
    os.replace(temporary,path)

def _sources():
    root=Path(__file__).resolve().parents[1]
    files=[p for directory in ('envs','envs_gen','scripts','env_cfg','description') for p in (root/directory).rglob('*') if p.is_file() and p.suffix in ('.py','.yml','.yaml','.json')]
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}

def _failure_evidence(task):
    """Copy existing diagnostics before scene destruction; never advance physics."""
    controller=getattr(task,'_triarm_contact',None)
    return deepcopy(dict(sim_step=getattr(task,'_sim_step',None),sim_time=getattr(task,'_sim_time',None),
        contact_events=getattr(controller,'events',[]),contact_history=getattr(controller,'history',[]),
        contact_last_sample=getattr(controller,'last_sample',None),
        support_samples=[dict(arm=e.get('arm'),state=e.get('state'),sample=e.get('last_support_sample'))
                         for e in getattr(controller,'entries',{}).values()],
        last_collision_check=getattr(task,'last_collision_check',None)))

def _save_failed_trajectory(task,args,row,replay):
    """Persist partial paths as diagnostics, never as a replay cache."""
    import pickle
    sides=('left','right','third') if args.get('robot_mode')=='tri_arm' else ('left','right')
    paths={side+'_joint_path':deepcopy(getattr(task,side+'_joint_path'))
           for side in sides if hasattr(task,side+'_joint_path')}
    counts={side:dict(plans=len(paths[side+'_joint_path']),consumed=getattr(task,side+'_cnt',None))
            for side in sides if side+'_joint_path' in paths}
    row['failed_trajectory_counts']=deepcopy(counts)
    phase='replay' if replay else 'planning'
    payload=dict(format='failed_collection_trajectory_v1',accepted=False,replayable=False,
                 phase=phase,seed=args.get('seed'),episode_index=args.get('now_ep_num'),
                 cache_counts=counts,partial_trajectories=paths)
    directory=Path(args['save_path'])/'failure_evidence';directory.mkdir(parents=True,exist_ok=True)
    path=directory/(phase+'_partial_trajectory.pkl')
    with path.open('xb') as stream:pickle.dump(payload,stream,protocol=pickle.HIGHEST_PROTOCOL)
    row['failed_trajectory']=dict(path=str(path.relative_to(args['save_path'])),
                                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(),accepted=False,replayable=False)

def _phase(task,args,row,replay):
    failure=None;setup_attempted=False;panda=args.get('panda_stack_collection_v1') is True
    row.update(started_at=time.time(),passed=False)
    try:
        if panda and replay:
            import pickle
            cache=Path(args['save_path'])/'_traj_data'/('episode'+str(args['now_ep_num'])+'.pkl')
            with cache.open('rb') as f:paths=pickle.load(f)
            args=replay_arguments(args,paths)
        setup_attempted=True
        task.setup_demo(**args)
        if replay:
            if panda:task.set_path_lst(args)
            else:
                paths=task.load_tran_data(args['now_ep_num'])
                task.set_path_lst(replay_arguments(args,paths))
        info=task.play_once()
        if not task.plan_success or getattr(task,'safety_abort',False):raise RuntimeError('Expert planning/execution failed')
        # Same additional settled window used by the previous full-task acceptance.
        for _ in range(250):task._step_scene()
        if replay:task._take_picture();verify_replay_consumed(task)
        if not task.check_success():raise RuntimeError('Real task success predicate failed')
        row['contacts']=contact_summary(task)
        if args.get('task_name')=='sort_woodenblocks_triarm' and row['contacts'] is None:raise RuntimeError('Missing woodenblock contact controller')
        if panda:
            from envs.task_support.stack_blocks_triarm.collection_evidence import finalize_phase
            row['panda_collection']=finalize_phase(task)
        row.update(sim_step=int(task._sim_step),sim_time=float(task._sim_time),
                   stable_seconds=None if getattr(task,'_sort_stable_since',None) is None else float(task._sim_time-task._sort_stable_since),
                   cache_counts={side:dict(plans=len(getattr(task,side+'_joint_path')),consumed=getattr(task,side+'_cnt')) for side in ('left','right','third') if hasattr(task,side+'_joint_path')})
        if not replay:task.save_traj_data(args['now_ep_num'])
        row['passed']=True
        return info
    except BaseException as error:
        failure=error;row['error']=traceback.format_exc();row['last_action_result']=deepcopy(getattr(task,'last_action_result',None))
        if setup_attempted:
            try:row['failure_evidence']=_failure_evidence(task)
            except Exception:row['diagnostic_error']=traceback.format_exc()
            try:_save_failed_trajectory(task,args,row,replay)
            except Exception:row['failed_trajectory_error']=traceback.format_exc()
            if panda:
                try:
                    from envs.task_support.stack_blocks_triarm.collection_evidence import save_failure
                    row['panda_failure']=save_failure(task,error)
                except Exception:row['panda_failure_error']=traceback.format_exc()
        else:row['failure_evidence_scope']='Rejected before new scene setup; no stale previous-episode state used'
        raise
    finally:
        try:
            if setup_attempted:task.close_env(clear_cache=True)
        except Exception:
            row['cleanup_error']=traceback.format_exc();row['passed']=False
            if failure is None:raise
        row['finished_at']=time.time()

def run_fixed_collection(task,args,seeds,output_root,*,instruction_builder=None):
    if args.get('task_name')=='stack_blocks_triarm' or 'panda_stack_collection_v1' in args:
        from envs.task_support.stack_blocks_triarm.collection_runtime import require_fixed_cli
        require_fixed_cli(args,seeds)
    if args.get('panda_stack_collection_v1') is True:
        from envs.task_support.stack_blocks_triarm.collection_lock import panda_collection_slot
        with panda_collection_slot():
            return _run_fixed_collection(task,args,seeds,output_root,instruction_builder=instruction_builder)
    return _run_fixed_collection(task,args,seeds,output_root,instruction_builder=instruction_builder)


def _run_fixed_collection(task,args,seeds,output_root,*,instruction_builder=None):
    seeds=list(seeds)
    if not seeds or any(type(s) is not int or s<0 for s in seeds) or len(seeds)!=len(set(seeds)):
        raise ValueError('Supply unique nonnegative integer seeds')
    if args.get('robot_mode') not in ('dual_arm','tri_arm'):raise ValueError('Unknown robot mode')
    root=Path(output_root).absolute()
    # No resume/overwrite semantics are implicit in this mode, even for empty roots.
    root.mkdir(parents=True,exist_ok=False)
    (root/'pending').mkdir();(root/'episodes').mkdir()
    report=dict(protocol='fixed_seed_collection_v1',started_at=time.time(),passed=False,seeds=seeds,
                task=args['task_name'],expert=type(task).__module__+'.'+type(task).__name__,
                source_sha256=_sources(),episodes=[])
    _write(root/'run.json',report)
    try:
        for index,seed in enumerate(seeds):
            work=root/'pending'/('seed_'+str(seed));work.mkdir()
            row=dict(seed=seed,episode_index=index,passed=False,phases={},
                     data_checks=dict(instruction='not_run',export='not_run',hdf5='not_run',raw='not_run',
                                      panda='not_run' if args.get('panda_stack_collection_v1') is True else 'not_applicable'))
            report['episodes'].append(row)
            _write(root/'run.json',report)
            base=deepcopy(args)
            for key in ('left_joint_path','right_joint_path','third_joint_path'):base.pop(key,None)
            base.update(seed=seed,now_ep_num=index,save_path=str(work),collect_data=False,eval_mode=False,render_freq=0,eval_video_log=False)
            if args.get('panda_stack_collection_v1') is True:base['fixed_seed_collection_v1']=True
            if base.get('stack_layout_v1') is not None:
                from scripts.panda_layout import resolve
                try:
                    base['layout_metadata']=resolve(base)
                    row['layout']=base['layout_metadata']
                    row['layout_generation']='legal'
                    _write(work/'layout.json',base['layout_metadata'])
                except Exception:
                    row['layout_generation']='failed'
                    raise
            planning=dict(base,need_plan=True,save_data=False)
            print('COLLECTION_PHASE',seed,'planning',flush=True)
            _phase(task,planning,row['phases'].setdefault('planning',{}),False)
            cache=work/'_traj_data'/('episode'+str(index)+'.pkl')
            row['trajectory_sha256']=hashlib.sha256(cache.read_bytes()).hexdigest();_write(work/'planning.json',row['phases']['planning'])
            _write(root/'run.json',report)
            print('COLLECTION_PHASE',seed,'replay_recording',flush=True)
            replay=dict(base,need_plan=False,save_data=True)
            info=_phase(task,replay,row['phases'].setdefault('replay',{}),True)
            if hashlib.sha256(cache.read_bytes()).hexdigest()!=row['trajectory_sha256']:raise RuntimeError('Replay mutated saved trajectory')
            _write(work/'replay.json',row['phases']['replay'])
            if instruction_builder is None:
                from scripts.collect_data import build_episode_instructions
                instruction_builder=build_episode_instructions
            row['data_checks']['instruction']='running';_write(root/'run.json',report)
            instructions=instruction_builder(replay,info,index)
            row['data_checks']['instruction']='passed'
            _write(work/'scene_info.json',{f'episode_{index}':info})
            row['data_checks']['export']='running';_write(root/'run.json',report)
            task.merge_pkl_to_hdf5_video(instructions=instructions['seen'])
            row['data_checks']['export']='passed'
            path=work/'data'/f'episode_{index:07d}.hdf5'
            arms=('left','right','arm_2') if args['robot_mode']=='tri_arm' else ('left','right')
            row['data_checks']['hdf5']='running';_write(root/'run.json',report)
            row['data_validation']=validate_episode(path,arms,expected_joint_dims=args["arm_joint_dims"])
            row['data_checks']['hdf5']='passed'
            row['data_checks']['raw']='running';_write(root/'run.json',report)
            row['cache_validation']=verify_against_cache(path,task.folder_path['cache'])
            row['data_checks']['raw']='passed'
            row['hdf5_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            if args.get('panda_stack_collection_v1') is True:
                from envs.task_support.stack_blocks_triarm.collection_validation import validate_panda_episode
                row['data_checks']['panda']='running';_write(root/'run.json',report)
                row['panda_data_validation']=validate_panda_episode(work,replay,path,task.folder_path['cache'])
                row['data_checks']['panda']='passed'
            if _sources()!=report['source_sha256']:raise RuntimeError('Source changed during collection')
            destination=root/'episodes'/('seed_'+str(seed))
            if destination.exists() or destination.is_symlink():raise FileExistsError(destination)
            work.rename(destination)
            row.update(passed=True,path=str(destination.relative_to(root)),hdf5=str((destination/'data'/path.name).relative_to(root)))
            _write(root/'run.json',report)
            print('COLLECTION_EPISODE_PASSED',seed,flush=True)
        report.update(passed=True,source_unchanged=True,finished_at=time.time());_write(root/'run.json',report)
        return report
    except BaseException:
        for episode in report['episodes']:
            for stage,status in episode.get('data_checks',{}).items():
                if status=='running':episode['data_checks'][stage]='failed'
        report.update(error=traceback.format_exc(),source_unchanged=(_sources()==report['source_sha256']),finished_at=time.time())
        _write(root/'run.json',report)
        raise
