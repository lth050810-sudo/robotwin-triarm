"""Generate a teacher reference with the unchanged native expert planning phase.

This is not an HDF5 collection run. Actual learning examples are recorded later
by run_panda_teacher through its public DecisionSession interface.
"""
from pathlib import Path
import argparse,json,os,sys,time,traceback,hashlib
p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--seed',required=True,type=int);p.add_argument('--output',required=True);a=p.parse_args()
job=Path(a.job);root=job/'src';out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
sys.path[:0]=[str(root),str(root/'tests'),str(root/'scripts'),str(job/'tools')];os.chdir(root)
from run_tri_panda_timing import install_instrumentation,resource
from panda_teacher_evidence import source_identity
from scripts.experiment_acceptance import assess_timing
from scripts.collection_pipeline import _phase
from scripts.robot_config import load_task_config
from scripts.panda_layout import resolve
from stack_continuous_motion_quality import evaluate
from envs.stack_blocks_triarm import stack_blocks_triarm
from envs.task_support.stack_blocks_triarm.collection_lock import panda_collection_slot
from reference_chain import verify_phase_chain
import envs.robot.triarm_execution as execution

def save(name,value):
    path=out/name;path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))
frozen=source_identity(root)
if frozen!=json.loads((job/'source-freeze.json').read_text()):raise ValueError('Source differs from frozen snapshot')
stats={};slow=[];records=[];restore=install_instrumentation(stats,slow)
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
    records.append(dict(phase='planning' if task.need_plan else 'replay',case=task.layout_metadata,actual=task.layout_actual,seed=kwargs['seed']))
    return result
stack_blocks_triarm.setup_demo=witnessed
error=None;started=time.time();before=resource();phase={};quality={};config=None
work=out/'collection/episodes'/f'seed_{a.seed}'
try:
    config,_=load_task_config('stack_blocks_triarm','stack_blocks_triarm_collect20')
    config.update(seed=a.seed,now_ep_num=0,save_path=str(work),collect_data=False,eval_mode=False,render_freq=0,eval_video_log=False,fixed_seed_collection_v1=True,need_plan=True,save_data=False)
    config['layout_metadata']=resolve(config)
    # The same native lock and native _phase used by run_fixed_collection.
    with panda_collection_slot():
        work.mkdir(parents=True,exist_ok=False)
        save(str(work.relative_to(out)/'layout.json'),config['layout_metadata'])
        _phase(stack_blocks_triarm(),config,phase,False)
    verify_phase_chain(work/'panda-evidence/planning',phase['panda_collection'])
    quality=evaluate(work/'panda-evidence/planning');save('planning-quality.json',quality)
except BaseException:error=traceback.format_exc();print(error,flush=True)
finally:
    restore();stack_blocks_triarm.setup_demo=original_setup
    timing=dict(current_budget_s=.1,preflight_budget_s=15.,current_returns=returns,statistics=stats,slow=slow,layout_records=records,started_at=started,finished_at=time.time(),before=before,after=resource())
    save('timing.json',timing)
unchanged=source_identity(root)==frozen;gate=assess_timing(timing,require_preflight=True)
passed=bool(error is None and phase.get('passed') and quality.get('passed') and gate['passed'] and unchanged and [r['phase'] for r in records]==['planning'])
save('collection/reference-plan.json',dict(format='teacher_reference_planning_v1',seed=a.seed,passed=passed,phase=phase,configuration=config,source_sha256=frozen,source_unchanged=unchanged,scope='native full expert planning only; no HDF5/replay collection claim'))
save('result.json',dict(passed=passed,seed=a.seed,reference_mode='planning_only',error=error,quality=quality,timing=gate,source_unchanged=unchanged,wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
print('REFERENCE_PLAN_COMPLETE',a.seed,passed,flush=True)
raise SystemExit(0 if passed else 1)
