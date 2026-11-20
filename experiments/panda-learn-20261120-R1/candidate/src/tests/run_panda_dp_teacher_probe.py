"""Collect actual scripted-teacher policy_contact_v2 decisions; no expert actuation."""
from pathlib import Path
import argparse,sys,os,json,time,gzip,traceback,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--config',default='stack_blocks_triarm_teacher');args=ap.parse_args();os.chdir(ROOT)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    def save(name,value):
        with (out/name).open('x') as f:json.dump(value,f,indent=2,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))
    from scripts.robot_config import load_task_config
    from scripts.panda_layout import resolve,validate_manifest
    from scripts.panda_learning import DecisionSession,validate_decisions
    from scripts.experiment_acceptance import assess_timing
    from panda_teacher_evidence import source_identity
    from panda_scripted_teacher import ScriptedTeacher
    from panda_teacher_evidence import load_reference,RecordedPhysics,assess_teacher
    from run_tri_panda_timing import install_instrumentation,resource
    from envs.stack_blocks_triarm import stack_blocks_triarm
    import envs.robot.triarm_execution as execution
    config,_=load_task_config('stack_blocks_triarm',args.config)
    config.update(seed=args.seed,now_ep_num=0,eval_mode=True,policy_contact_v2=True,need_plan=True,
                  save_data=False,collect_data=False,save_path=str(out/'unused'),render_freq=0,eval_video_log=False)
    layout=resolve(config);mp=ROOT/config['stack_layout_v1']['manifest'];manifest=validate_manifest(json.loads(mp.read_text()))
    case=next(c for c in manifest['cases'] if c['episode_seed']==args.seed)
    script,reference=load_reference(case,config['robot_metadata'],stride=manifest['teacher_stride'])
    frozen=source_identity(ROOT);binding=dict(seed=args.seed,layout=layout,case=case,configuration=config,source_sha256=frozen,
        reference=reference,script=script,teacher_version='scripted-teacher-v3-dp-codec-probe',resources=resource(),started_at=time.time())
    save('binding.json',binding)
    teacher=ScriptedTeacher(script);task=stack_blocks_triarm();session=None;guard=None;trace=[];terminal={};error=None;validation={};physical={};initial_step=None;trace_start=0
    stats={};slow=[];restore=install_instrumentation(stats,slow)
    current=execution.ExecutionGuard.__init__.__kwdefaults__['current_query']
    returns=dict(calls=0,rejected=0,max_inner_elapsed_s=0.,max_outer_elapsed_s=0.,outliers=[])
    def observed(task):
        start=time.monotonic();result=None
        try:result=current(task);return result
        finally:
            wall=time.monotonic()-start;accepted=isinstance(result,dict) and result.get('accepted') is True
            inner=None if result is None else result.get('elapsed_s')
            returns['calls']+=1;returns['rejected']+=not accepted;returns['max_outer_elapsed_s']=max(returns['max_outer_elapsed_s'],wall)
            if inner is not None:returns['max_inner_elapsed_s']=max(returns['max_inner_elapsed_s'],inner)
            if wall>=.1 or not accepted:returns['outliers'].append(dict(step=task._sim_step,wall_s=wall,inner_elapsed_s=inner,accepted=accepted,reason='query_exception' if result is None else result.get('reason'),detail=None if result is None else result.get('detail')))
    execution.check_current=observed;execution.ExecutionGuard.__init__.__kwdefaults__['current_query']=observed
    try:
        task.setup_demo(**config)
        session=DecisionSession(task,out/'decisions',instruction='Stack blue, then red, then green at the specified world XY; return all arms home.',label_source='scripted_teacher',provenance=binding)
        initial_step=task._sim_step;trace_start=len(task.factory_trace);guard=RecordedPhysics(task)
        for method in ('play_once','approach_all','close_all','sync_lift','park_waiting_green','prepare_top_transport','stage_top_for_placement','grasp_actor','place_actor','hold_grasp_positions','prepare_grippers'):
            def forbidden(*a,_method=method,**kw):raise ValueError('Teacher invoked forbidden expert method '+_method)
            setattr(task,method,forbidden)
        for _ in range(manifest['max_requests']):
            obs=session.observe()
            if task.policy_check_success():break
            payload=teacher.choose(obs)
            if payload is not None:
                from policy.robofactory_dp_panda.codec import encode_payload, decode_payload
                payload=decode_payload(encode_payload(payload),obs)
            if payload is None:raise ValueError('Teacher candidates exhausted before physical success')
            accepted=guard.step(session,payload)
            with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(dict(index=session.index-1,label=teacher.label,accepted=accepted,sim_step=task._sim_step,reason=(task.last_action_result or {}).get('reason')),default=str)+'\n')
            print('DECISION',session.index,teacher.label,accepted,task._sim_step,flush=True)
        else:raise ValueError('Frozen teacher request bound exhausted')
    except Exception:error=traceback.format_exc();print(error,flush=True)
    finally:
        restore()
        timing=dict(current_budget_s=.1,preflight_budget_s=15.,current_returns=returns,statistics=stats,slow=slow)
        save('timing.json',timing)
        if session is not None:
            trace=task.factory_trace[trace_start:];terminal=task.policy_completion_feedback();terminal['pending']=task.get_policy_contact_info()['pending'];terminal['safety_abort']=task.safety_abort
            try:
                session.finish();validation=validate_decisions(session.root,require_full=True)
            except Exception:validation=dict(passed=False,error=traceback.format_exc())
            labels=[r['label'] for r in teacher.history]
            physical=assess_teacher(trace,session.rows,labels,terminal,dict(goal_xy=list(task.STACK_XY),table_z=.740+task.table_z_bias),initial_step,task._sim_step)
            save('terminal.json',terminal);save('teacher-audit.json',dict(history=teacher.history,approach=teacher.approach.history,physics_calls=guard.calls,initial_step=initial_step,end_step=task._sim_step))
            with gzip.open(out/'physical_trace.json.gz','wt') as f:json.dump(trace,f,default=str)
            save('contact-events.json',task._triarm_contact.events)
        task.close_env(clear_cache=True)
    time_result=assess_timing(timing,require_preflight=True);unchanged=source_identity(ROOT)==frozen
    passed=bool(error is None and validation.get('passed') and validation.get('full_task_bc_candidate') and physical.get('passed') and time_result['passed'] and unchanged and terminal.get('pending') is None and not terminal.get('safety_abort'))
    result=dict(passed=passed,error=error,layout=layout,teacher_version='scripted-teacher-v3-dp-codec-probe',requests=0 if session is None else len(session.rows),positive_labels=0 if session is None else sum(r['positive_label'] for r in session.rows),rejected_requests=0 if session is None else sum(not r['returned_accepted'] for r in session.rows),validation=validation,physical=physical,timing=time_result,source_unchanged=unchanged,finished_at=time.time(),scope='teacher data/interface validation; no learned-model performance')
    save('result.json',result);print(json.dumps(result),flush=True)
    return 0 if passed else 1
if __name__=='__main__':raise SystemExit(main())
