"""Public-boundary DP evaluation or explicitly labelled diagnostic replay."""
from pathlib import Path
import argparse,json,sys,os,time,traceback,gzip,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['model','replay'],required=True);p.add_argument('--seed',type=int,default=0);p.add_argument('--output',required=True);p.add_argument('--socket');p.add_argument('--reference');p.add_argument('--include-time',action='store_true');p.add_argument('--observed-holding',action='store_true');p.add_argument('--rotation-representation',choices=['quaternion','matrix6d'],default='quaternion');p.add_argument('--copy-lag-feedback',action='store_true');p.add_argument('--opening-targets',action='store_true');p.add_argument('--foundation-settle');args=p.parse_args()
    if args.mode=='model' and (not args.socket or args.reference):raise ValueError('Model requires socket and forbids reference')
    if args.mode=='replay' and (not args.reference or args.socket):raise ValueError('Replay requires reference only')
    if args.mode!='model' and args.observed_holding:raise ValueError('Observed holding is a separately labelled model adapter, not literal replay')
    from policy.robofactory_dp_panda.runtime import resolve_paths,terminal_status
    args.output,args.reference,args.socket=resolve_paths(args.output,args.reference,args.socket)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);os.chdir(ROOT)
    def save(name,value):
        with (out/name).open('x') as f:json.dump(value,f,indent=2,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))
    from scripts.robot_config import load_task_config
    from scripts.panda_learning import DecisionSession,validate_decisions
    from scripts.experiment_acceptance import assess_timing
    from panda_teacher_evidence import RecordedPhysics,source_identity
    from run_tri_panda_timing import install_instrumentation
    from envs.stack_blocks_triarm import stack_blocks_triarm
    import envs.robot.triarm_execution as execution
    from policy.robofactory_dp_panda.codec import encode_payload,decode_payload
    from policy.robofactory_dp_panda.transport import PolicyClient
    config,_=load_task_config('stack_blocks_triarm','stack_blocks_triarm_teacher')
    config.update(seed=args.seed,now_ep_num=0,eval_mode=True,policy_contact_v2=True,need_plan=True,save_data=False,collect_data=False,save_path=str(out/'unused'),render_freq=0,eval_video_log=False)
    reference=None
    if args.mode=='replay':
        root=Path(args.reference);validate_decisions(root,require_full=True)
        count=json.loads((root/'manifest.json').read_text())['decisions']
        reference=[json.loads((root/f'decision-{i:06d}.json').read_text()) for i in range(count)]
    settle = None
    if args.foundation_settle:
        if args.mode != 'model':raise ValueError('Settling policy requires model mode')
        from policy.robofactory_dp_panda.foundation_settle import FoundationSettle
        settings=json.loads(Path(args.foundation_settle).read_text())
        if 'red' in settings:
            from policy.robofactory_dp_panda.red_transport import TriarmPlacement
            settle=TriarmPlacement(settings)
        else:
            settle=FoundationSettle(settings['config'])
    client=PolicyClient(args.socket,foundation_settle=settle,opening_targets=args.opening_targets,copy_lag_feedback=args.copy_lag_feedback,include_time=args.include_time,rotation_representation=args.rotation_representation) if args.mode=='model' else None
    frozen=source_identity(ROOT)
    adapter={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'policy/robofactory_dp_panda').glob('*.py')}
    save('binding.json',dict(arguments=vars(args),native_source_sha256=frozen,adapter_source_sha256=adapter,configuration=config))
    stats={};slow=[];restore=install_instrumentation(stats,slow)
    original=execution.ExecutionGuard.__init__.__kwdefaults__['current_query']
    returns=dict(calls=0,rejected=0,max_inner_elapsed_s=0.,max_outer_elapsed_s=0.,outliers=[])
    def query(task):
        start=time.monotonic();result=None
        try:result=original(task);return result
        finally:
            wall=time.monotonic()-start;accepted=isinstance(result,dict) and result.get('accepted') is True
            returns['calls']+=1;returns['rejected']+=not accepted;returns['max_outer_elapsed_s']=max(wall,returns['max_outer_elapsed_s'])
            inner=0 if result is None else result.get('elapsed_s',0);returns['max_inner_elapsed_s']=max(inner,returns['max_inner_elapsed_s'])
            if wall>=.1 or not accepted:returns['outliers'].append(dict(step=task._sim_step,wall_s=wall,inner_elapsed_s=inner,accepted=accepted))
    execution.check_current=query;execution.ExecutionGuard.__init__.__kwdefaults__['current_query']=query
    task=stack_blocks_triarm();session=None;guard=None;error=None;terminal={};validation={};manifest={};trace_start=0;zero=0
    save('run.json',dict(mode=args.mode,seed=args.seed,reference=args.reference,observed_holding=args.observed_holding,scope='development evaluation',started=time.time()))
    try:
        task.setup_demo(**config)
        session=DecisionSession(task,out/'decisions',instruction='Stack blue, then red, then green at the specified world XY; return all arms home.',label_source='model' if client else 'interface_probe',provenance=dict(mode=args.mode,observed_holding=args.observed_holding))
        guard=RecordedPhysics(task);trace_start=len(task.factory_trace)
        for method in ('play_once','approach_all','close_all','sync_lift','park_waiting_green','prepare_top_transport','stage_top_for_placement','grasp_actor','place_actor','hold_grasp_positions','prepare_grippers'):
            def forbidden(*a,_method=method,**kw):raise ValueError('Forbidden expert operation: '+_method)
            setattr(task,method,forbidden)
        for index in range(256):
            obs=session.observe()
            if task.policy_check_success():break
            if task.safety_abort:raise ValueError('Safety stop')
            start=time.monotonic()
            if client:
                prediction=client.predict(obs)
                save(f'prediction-{index:06d}.json',dict(prediction=prediction,observation_step=obs['sim_step'],inference_s=time.monotonic()-start))
                payload=decode_payload(prediction,obs,observed_holding=args.observed_holding)
            else:
                if index>=len(reference):raise ValueError('Replay exhausted')
                if obs['sim_step']!=reference[index]['observation_step']:raise ValueError('Replay clock diverged')
                payload=decode_payload(encode_payload(reference[index]['payload']),obs)
            elapsed=time.monotonic()-start;before=task._sim_step;accepted=guard.step(session,payload)
            if reference is not None and accepted!=reference[index]['returned_accepted']:raise ValueError('Replay acceptance diverged')
            zero=zero+1 if task._sim_step==before else 0
            row=dict(index=index,accepted=accepted,sim_step=task._sim_step,inference_s=elapsed,feedback=task.last_action_result)
            with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(row,default=str)+'\n')
            print(json.dumps(dict(index=index,accepted=accepted,sim_step=task._sim_step)),flush=True)
            status=terminal_status(task.policy_check_success(),task.safety_abort,index+1,256)
            if status=='safety':raise ValueError('Safety stop')
            if status=='success':break
            if status=='budget':raise ValueError('Request budget exhausted')
            if zero>=5:raise ValueError('Consecutive zero-step refusal budget exceeded')
        else:raise ValueError('Request budget exhausted')
    except Exception:error=traceback.format_exc();print(error,flush=True)
    finally:
        timing=dict(current_budget_s=.1,preflight_budget_s=15.,current_returns=returns,statistics=stats,slow=slow)
        save('timing.json',timing)
        if session is not None:
            try:
                terminal=task.policy_completion_feedback();terminal['pending']=task.get_policy_contact_info()['pending'];terminal['safety_abort']=task.safety_abort
                manifest=session.finish();validation=validate_decisions(session.root)
                with gzip.open(out/'physical_trace.json.gz','wt') as f:json.dump(task.factory_trace[trace_start:],f,default=str)
                save('contact-events.json',task._triarm_contact.events)
            except Exception:error=(error or '')+'\n'+traceback.format_exc()
        restore();execution.check_current=original;execution.ExecutionGuard.__init__.__kwdefaults__['current_query']=original
        task.close_env(clear_cache=True)
    time_result=assess_timing(timing,require_preflight=True)
    unchanged=source_identity(ROOT)==frozen and all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in adapter.items())
    passed=bool(error is None and manifest.get('completed') and validation.get('passed') and time_result['passed'] and unchanged and terminal.get('pending') is None and not terminal.get('safety_abort'))
    result=dict(passed=passed,mode=args.mode,observed_holding=args.observed_holding,error=error,manifest=manifest,validation=validation,timing=time_result,terminal=terminal,source_unchanged=unchanged,recorded_physics_calls=None if guard is None else guard.calls,motion_quality='requires independent assessment; not claimed',learned_success=bool(passed and client))
    save('result.json',result);print(json.dumps(result,default=str),flush=True)
    return 0 if passed else 1
if __name__=='__main__':raise SystemExit(main())
