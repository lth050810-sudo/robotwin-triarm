"""Model failure -> explicit teacher intervention. Never a model evaluation."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import os
import sys
import time
import traceback


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--socket',required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--sampling-seed',type=int,default=42)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.source.resolve();out=args.output.resolve()
    sys.path[:0]=[str(root),str(root/'tests'),str(Path(__file__).parent)]
    os.chdir(root);out.mkdir(parents=True,exist_ok=False)
    def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    def save(name,value):
        with (out/name).open('x') as f:json.dump(value,f,indent=2,allow_nan=False,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))
    from scripts.robot_config import load_task_config
    from scripts.panda_layout import validate_manifest,resolve
    from scripts.panda_learning import DecisionSession,validate_decisions
    from scripts.experiment_acceptance import assess_timing
    from panda_teacher_evidence import RecordedPhysics,source_identity,load_reference
    from run_tri_panda_timing import install_instrumentation
    from envs.stack_blocks_triarm import stack_blocks_triarm
    import envs.robot.triarm_execution as execution
    from policy.robofactory_dp_panda.transport import PolicyClient
    from policy.robofactory_dp_panda.codec import decode_payload
    from recovery_teacher import make_recovery_teacher
    from recovery_acceptance import assess_recovery,origin_mask,require_recovery_evidence
    config,_=load_task_config('stack_blocks_triarm','stack_blocks_triarm_teacher')
    config.update(seed=args.seed,now_ep_num=0,eval_mode=True,policy_contact_v2=True,need_plan=True,
                  save_data=False,collect_data=False,save_path=str(out/'unused'),render_freq=0,eval_video_log=False)
    cases=validate_manifest(json.loads((root/config['stack_layout_v1']['manifest']).read_text()))
    case=next(c for c in cases['cases'] if c['episode_seed']==args.seed)
    if case['split']!='development':raise ValueError('Recovery collection is development-only')
    script,reference=load_reference(case,config['robot_metadata'],stride=cases['teacher_stride'])
    servers=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:argv=[v.decode() for v in (path/'cmdline').read_bytes().split(b'\0') if v]
        except (FileNotFoundError,PermissionError,UnicodeDecodeError):continue
        if 'policy.robofactory_dp_panda.serve' in argv and '--socket' in argv and argv[argv.index('--socket')+1]==args.socket:
            if (Path(argv[argv.index('--checkpoint')+1]).resolve()!=args.checkpoint.resolve()
                    or int(argv[argv.index('--seed')+1])!=args.sampling_seed):raise ValueError('Live inference server differs from declared model')
            servers.append(dict(pid=int(path.name),argv=argv))
    if len(servers)!=1:raise ValueError('Cannot bind unique live checkpoint inference server')
    native=source_identity(root)
    sources={str(p):sha(p) for p in [Path(__file__).resolve(),Path(__file__).with_name('recovery_teacher.py').resolve(),Path(__file__).with_name('recovery_acceptance.py').resolve(),*(root/'policy/robofactory_dp_panda').glob('*.py')]}
    binding=dict(mode='model_then_recovery_teacher',learned_success=False,arguments=vars(args),configuration=config,
                 layout=resolve(config),case=case,reference=reference,script=script,servers=servers,
                 checkpoint_sha256=sha(args.checkpoint),native_source_sha256=native,collector_adapter_sha256=sources,
                 model_variant='raw_membership',started_at=time.time())
    save('binding.json',binding)
    client=PolicyClient(args.socket,include_time=True)
    stats={};slow=[];restore=install_instrumentation(stats,slow)
    original=execution.ExecutionGuard.__init__.__kwdefaults__['current_query']
    returns=dict(calls=0,rejected=0,max_inner_elapsed_s=0.,max_outer_elapsed_s=0.,outliers=[])
    def query(task):
        start=time.monotonic();result=None
        try:result=original(task);return result
        finally:
            wall=time.monotonic()-start;accepted=isinstance(result,dict) and result.get('accepted') is True
            inner=0. if result is None else result.get('elapsed_s',0.)
            returns['calls']+=1;returns['rejected']+=not accepted
            returns['max_outer_elapsed_s']=max(returns['max_outer_elapsed_s'],wall)
            returns['max_inner_elapsed_s']=max(returns['max_inner_elapsed_s'],inner)
            if wall>=.1 or not accepted:returns['outliers'].append(dict(step=task._sim_step,wall_s=wall,inner_elapsed_s=inner,accepted=accepted))
    execution.check_current=query;execution.ExecutionGuard.__init__.__kwdefaults__['current_query']=query
    task=stack_blocks_triarm();session=None;guard=None;teacher=None;handoff=None;ledger=[];error=None
    initial_step=None;trace_start=0;terminal={};validation={};physical={};manifest={};mask=[]
    try:
        task.setup_demo(**config)
        session=DecisionSession(task,out/'decisions',instruction='Stack blue, then red, then green at the specified world XY; return all arms home.',
                                label_source='interface_probe',provenance=dict(mode='model_then_recovery_teacher',binding_sha256=sha(out/'binding.json')))
        initial_step=task._sim_step;trace_start=len(task.factory_trace);guard=RecordedPhysics(task)
        for method in ('play_once','approach_all','close_all','sync_lift','park_waiting_green','prepare_top_transport','stage_top_for_placement','grasp_actor','place_actor','hold_grasp_positions','prepare_grippers'):
            def forbidden(*a,_method=method,**kw):raise ValueError('Forbidden unrecorded expert operation: '+_method)
            setattr(task,method,forbidden)
        for index in range(cases['max_requests']):
            obs=session.observe()
            if task.policy_check_success():break
            if task.safety_abort:raise ValueError('Safety stopped recovery collection')
            origin='model' if teacher is None else 'teacher'
            if origin=='model':
                if index>=32:raise ValueError('Model prefix reached collection bound without eligible rejection')
                prediction=client.predict(obs)
                save(f'prediction-{index:06d}.json',dict(prediction=prediction,observation_step=obs['sim_step']))
                payload=decode_payload(prediction,obs)
            else:
                payload=teacher.choose(obs)
                if payload is None:raise ValueError('Recovery teacher exhausted before task success')
            accepted=guard.step(session,payload)
            artifacts={f'decision-{index:06d}{suffix}':sha(session.root/f'decision-{index:06d}{suffix}') for suffix in ('.json','-request.json','.npz')}
            entry=dict(index=index,origin=origin,artifacts=artifacts)
            if origin=='teacher':entry['teacher_label']=teacher.label
            else:entry['prediction_sha256']=sha(out/f'prediction-{index:06d}.json')
            ledger.append(entry)
            with (out/'controllers.jsonl').open('a') as f:f.write(json.dumps(entry)+'\n')
            row=dict(index=index,origin=origin,accepted=accepted,sim_step=task._sim_step,teacher_label=entry.get('teacher_label'),reason=(task.last_action_result or {}).get('reason'))
            with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(row,default=str)+'\n')
            print(json.dumps({k:row[k] for k in ('index','origin','accepted','sim_step','teacher_label')}),flush=True)
            if origin=='model' and not accepted:
                actual=session.rows[-1]
                if actual['end_step']!=actual['observation_step']:raise ValueError('Cannot hand off after partially executed rejection')
                post=session.observe();teacher,start=make_recovery_teacher(script,post)
                handoff=dict(model_index=index,reference_start=start,reference_label=script[start]['label'],sim_step=task._sim_step,
                             trigger_decision_sha256=artifacts[f'decision-{index:06d}.json'],reference_binding_sha256=sha(out/'binding.json'))
                save('handoff.json',handoff)
        else:raise ValueError('Original teacher request budget exhausted')
        if handoff is None:raise ValueError('No recovery intervention occurred')
    except Exception:error=traceback.format_exc();print(error,flush=True)
    finally:
        restore();execution.check_current=original;execution.ExecutionGuard.__init__.__kwdefaults__['current_query']=original
        timing=dict(current_budget_s=.1,preflight_budget_s=15.,current_returns=returns,statistics=stats,slow=slow)
        save('timing.json',timing)
        if session is not None:
            try:
                terminal=task.policy_completion_feedback();terminal['pending']=task.get_policy_contact_info()['pending'];terminal['safety_abort']=task.safety_abort
                manifest=session.finish();validation=validate_decisions(session.root)
                trace=task.factory_trace[trace_start:]
                with gzip.open(out/'physical_trace.json.gz','wt') as f:json.dump(trace,f,default=str)
                save('contact-events.json',task._triarm_contact.events)
                if handoff is not None:mask=origin_mask(session.rows,ledger,session.root,handoff['model_index'])
                physical=assess_recovery(trace,session.rows,ledger,terminal,dict(goal_xy=list(task.STACK_XY),table_z=.740+task.table_z_bias),initial_step,task._sim_step,guard.calls)
            except Exception:error=(error or '')+'\n'+traceback.format_exc()
        task.close_env(clear_cache=True)
    unchanged=source_identity(root)==native and all(sha(path)==digest for path,digest in sources.items())
    result=dict(mode='model_then_recovery_teacher',learned_success=False,error=error,manifest=manifest,validation=validation,
                physical=physical,timing=assess_timing(timing,require_preflight=True),source_unchanged=unchanged,terminal=terminal,
                handoff=handoff,teacher_positive_labels=sum(mask),model_requests=sum(e['origin']=='model' for e in ledger),
                teacher_requests=sum(e['origin']=='teacher' for e in ledger),recorded_physics_calls=None if guard is None else guard.calls,
                controllers_sha256=sha(out/'controllers.jsonl') if ledger else None,binding_sha256=sha(out/'binding.json'),
                handoff_sha256=sha(out/'handoff.json') if handoff else None,scope='mixed-origin recovery collection; not full-teacher demonstration and not learned model success')
    try:
        require_recovery_evidence(result)
        if not mask:raise ValueError('No verified teacher supervision mask')
        result['passed']=True
    except ValueError as exc:result['passed']=False;result['eligibility_error']=str(exc)
    save('result.json',result)
    print(json.dumps({k:result[k] for k in ('passed','learned_success','model_requests','teacher_requests','teacher_positive_labels','error')}),flush=True)
    return 0 if result['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
