"""Bounded engineering run using the real collection entry and offline timing gate."""
from pathlib import Path
import argparse,sys,os,json,time,hashlib,traceback,copy
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--config',default='stack_blocks_triarm_learning')
    parser.add_argument('--output',required=True);parser.add_argument('--evidence',required=True)
    args=parser.parse_args();os.chdir(ROOT)
    out=Path(args.output);e=Path(args.evidence)
    if out.exists() or out.is_symlink():raise FileExistsError(out)
    e.mkdir(parents=True,exist_ok=False)
    from scripts.collect_data import main as collect
    from scripts.robot_config import load_task_config
    from scripts.panda_layout import resolve
    from scripts.experiment_acceptance import assess
    from scripts.collection_pipeline import _sources
    from run_tri_panda_timing import install_instrumentation,resource
    from stack_continuous_motion_quality import evaluate
    import envs.robot.triarm_execution as execution
    config,_=load_task_config('stack_blocks_triarm',args.config)
    layout=resolve(dict(config,seed=args.seed))
    manifest=dict(seed=args.seed,configuration=config,layout=layout,source_sha256=_sources(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        output=str(out),argv=sys.argv,resources=resource(),started_at=time.time())
    def save(name,value):
        with (e/name).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
    save('run-binding.json',manifest)
    stats={};slow=[];restore=install_instrumentation(stats,slow)
    current=execution.ExecutionGuard.__init__.__kwdefaults__['current_query']
    returns=dict(calls=0,rejected=0,max_inner_elapsed_s=0.,max_outer_elapsed_s=0.,outliers=[])
    def observed(task):
        start=time.monotonic();result=None
        try:
            result=current(task)
            return result
        finally:
            wall=time.monotonic()-start
            accepted=isinstance(result,dict) and result.get('accepted') is True
            inner=None if result is None else result.get('elapsed_s')
            returns['calls']+=1;returns['rejected']+=not accepted
            returns['max_outer_elapsed_s']=max(returns['max_outer_elapsed_s'],wall)
            if inner is not None:returns['max_inner_elapsed_s']=max(returns['max_inner_elapsed_s'],inner)
            if wall>=.1 or not accepted:
                returns['outliers'].append(dict(step=task._sim_step,phase=task.factory_phase,
                    wall_s=wall,inner_elapsed_s=inner,accepted=accepted,
                    reason='query_exception' if result is None else result.get('reason'),
                    detail=None if result is None else result.get('detail')))
    execution.check_current=observed
    execution.ExecutionGuard.__init__.__kwdefaults__['current_query']=observed
    error=None
    try:collect('stack_blocks_triarm',args.config,fixed_seeds=[args.seed],output_root=str(out))
    except BaseException:error=traceback.format_exc()
    finally:
        restore()
        timing=dict(current_budget_s=.1,preflight_budget_s=15.,current_returns=returns,
                    statistics=stats,slow=slow,finished_at=time.time())
        save('timing.json',timing)
    report=json.loads((out/'run.json').read_text()) if (out/'run.json').exists() else {}
    result=assess(report,timing);result.update(error=error,quality=[],layout_generation_failures=0,legal_layout_expert_failures=0)
    for row in report.get('episodes',[]):
        result['layout_generation_failures']+=row.get('layout_generation')=='failed'
        result['legal_layout_expert_failures']+=row.get('layout_generation')=='legal' and any(
            row.get('phases',{}).get(p,{}).get('passed') is not True for p in ('planning','replay'))
        if row.get('passed'):
            for phase in ('planning','replay'):
                try:quality=evaluate(out/row['path']/'panda-evidence'/phase)
                except Exception:quality=dict(passed=False,error=traceback.format_exc())
                result['quality'].append(quality)
    if len(result['quality'])!=2 or not all(q['passed'] for q in result['quality']):
        result['failures'].append('motion_quality_failed_or_missing')
    if _sources()!=manifest['source_sha256']:result['failures'].append('source_changed')
    if error and not result['failures']:result['failures'].append('runner_error')
    result['passed']=not result['failures']
    save('acceptance.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='quality'}),flush=True)
    return 0 if result['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
