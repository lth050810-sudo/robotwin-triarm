"""Observe the unchanged native expert collection, preserving all failures."""
from pathlib import Path
import argparse,json,os,sys,time,traceback,hashlib
p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--seed',required=True,type=int);p.add_argument('--output',required=True);a=p.parse_args()
job=Path(a.job);root=job/'src';out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(root),str(root/'tests'),str(root/'scripts')];os.chdir(root)
from run_tri_panda_timing import install_instrumentation,resource
from panda_teacher_evidence import source_identity
from scripts.experiment_acceptance import assess,assess_timing
from stack_continuous_motion_quality import evaluate
from envs.stack_blocks_triarm import stack_blocks_triarm
import envs.robot.triarm_execution as execution
from scripts.collect_data import main

def save(name,value):
    with (out/name).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
frozen=source_identity(root);stats={};slow=[];records=[];restore=install_instrumentation(stats,slow)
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
original_setup=stack_blocks_triarm.setup_demo
def witnessed(task,**kwargs):
    result=original_setup(task,**kwargs)
    layout=task.layout_metadata
    records.append(dict(phase='planning' if task.need_plan else 'replay',case=layout,actual=task.layout_actual,seed=kwargs['seed']))
    return result
stack_blocks_triarm.setup_demo=witnessed
error=None;started=time.time();before=resource();code=None
try:code=main('stack_blocks_triarm','stack_blocks_triarm_collect20',fixed_seeds=[a.seed],output_root=str(out/'collection'))
except BaseException:error=traceback.format_exc();print(error,flush=True)
finally:
    restore();stack_blocks_triarm.setup_demo=original_setup
    timing=dict(current_budget_s=.1,preflight_budget_s=15.,current_returns=returns,statistics=stats,slow=slow,layout_records=records,started_at=started,finished_at=time.time(),before=before,after=resource())
    save('timing.json',timing)
quality=[];acceptance={};timing_check=assess_timing(timing,require_preflight=True)
try:
    run=json.loads((out/'collection/run.json').read_text());acceptance=assess(run,timing)
    for phase in ('planning','replay'):
        proof=evaluate(out/'collection/episodes'/f'seed_{a.seed}'/'panda-evidence'/phase);quality.append(proof);save(phase+'-quality.json',proof)
except Exception:error=(error or '')+traceback.format_exc()
unchanged=source_identity(root)==frozen
passed=bool(error is None and code in (None,0) and acceptance.get('passed') and timing_check['passed'] and len(quality)==2 and all(v['passed'] for v in quality) and unchanged and [r['phase'] for r in records]==['planning','replay'])
save('result.json',dict(passed=passed,seed=a.seed,error=error,return_value=code,acceptance=acceptance,timing=timing_check,quality=quality,source_unchanged=unchanged,wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
print('REFERENCE_COMPLETE',a.seed,passed,flush=True)
raise SystemExit(0 if passed else 1)
