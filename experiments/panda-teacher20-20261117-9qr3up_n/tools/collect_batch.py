"""Serial experiment orchestration; unchanged native expert and teacher executors."""
from pathlib import Path
import argparse,copy,hashlib,json,os,resource,subprocess,sys,time,traceback
import yaml
from process_evidence import run_recorded
from reference_chain import get_reference_result

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)

def assert_frozen(job):
    root=job/'src';sys.path[:0]=[str(root),str(root/'tests')]
    from panda_teacher_evidence import source_identity
    if source_identity(root)!=json.loads((job/'source-freeze.json').read_text()):raise ValueError('Source differs from frozen collection snapshot')

def bind(job,seed,reference,version):
    assert_frozen(job)
    root=job/'src';sys.path[:0]=[str(root),str(root/'tests')]
    from scripts.panda_layout import validate_manifest
    from scripts.robot_config import load_task_config
    from panda_teacher_evidence import load_reference
    result=get_reference_result(reference)
    if result.get('passed') is not True or result.get('seed')!=seed:raise ValueError('Unaccepted or mismatched reference')
    from reference_chain import verify_reference_chain
    verify_reference_chain(reference,seed)
    base=json.loads((job/'layouts.json').read_text())
    case=copy.deepcopy(next(c for c in base['cases'] if c['episode_seed']==seed))
    timing=json.loads((reference/'timing.json').read_text())
    expected_phases=['planning'] if result.get('reference_mode')=='planning_only' else ['planning','replay']
    if [r['phase'] for r in timing['layout_records']]!=expected_phases:raise ValueError('Incomplete geometry witness')
    if any(r['seed']!=seed or r['case']!=case['layout'] for r in timing['layout_records']):raise ValueError('Layout witness differs')
    path=reference/'collection/episodes'/f'seed_{seed}'/'panda-evidence/planning'
    case.update(reference=str(path),reference_episode_seed=seed,reference_sha256={n:sha(path/n) for n in ('result.json','commands.json.gz','physical_trace.json.gz','phase-manifest.json')},geometry_witness=dict(kind='timing_layout_records',path=str(reference/'timing.json'),sha256=sha(reference/'timing.json')))
    acceptance=reference/('acceptance-review.json' if (reference/'acceptance-review.json').exists() else 'result.json')
    case['reference_acceptance']=dict(path=str(acceptance),sha256=sha(acceptance))
    manifest=validate_manifest(dict(base,cases=[case],execution_order=[seed]))
    mp=job/'runs'/f'teacher-{seed}-{version}-manifest.json';save(mp,manifest)
    cfg=yaml.safe_load((root/'env_cfg/task_config/stack_blocks_triarm_teacher.yml').read_text())
    cfg['stack_layout_v1']=dict(mode='development_manifest',max_offset_m=.01,manifest=str(mp),manifest_sha256=sha(mp))
    # Absolute config paths are supported by load_task_config. Keep immutable
    # per-run bindings outside the shared frozen source tree.
    name=str(job/'runs'/f'stack_blocks_triarm_teacher20_{seed}_{version}')
    with Path(name+'.yml').open('x') as f:yaml.safe_dump(cfg,f,sort_keys=False)
    config,_=load_task_config('stack_blocks_triarm',name)
    script,proof=load_reference(case,config['robot_metadata'],stride=manifest['teacher_stride'])
    save(job/'runs'/f'teacher-{seed}-{version}-reference-check.json',dict(passed=True,candidates=len(script),proof=proof))
    return name

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--job',required=True);ap.add_argument('--seeds',type=int,nargs='+',required=True);ap.add_argument('--version',default='v1');ap.add_argument('--gpu',default='0');ap.add_argument('--reference-version',default='v1');ap.add_argument('--reference-mode',choices=['full_collection','planning_only'],default='full_collection');a=ap.parse_args()
    job=Path(a.job);root=job/'src';os.chdir(root);resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    allowed=json.loads((job/'layouts.json').read_text())['execution_order']
    if len(set(a.seeds))!=len(a.seeds) or any(s not in allowed for s in a.seeds):raise ValueError('Outside frozen development layouts')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',PYTHONUTF8='1',PYTHONPATH=str(root)+':'+str(root/'tests'))
    interpreter='/root/robotwin-runtime-20261024/venv/bin/python'
    batch=job/'runs'/f'batch-{a.seeds[0]}-{a.version}.json';assert not batch.exists()
    rows=[]
    def run(command,label):
        assert_frozen(job)
        code=run_recorded([interpreter,'-u','-B',*command],job/'runs'/(label+'.log'),job/'runs'/(label+'-exit.json'),cwd=root,env=env)
        assert_frozen(job)
        return code
    for seed in a.seeds:
        row=dict(seed=seed,passed=False,started_at=time.time());rows.append(row)
        try:
            ref_label=f'reference-{seed}-{a.reference_version}';reference=job/'runs'/ref_label
            if reference.exists():
                if not (reference/'result.json').exists():raise ValueError('Reference still running or incomplete')
                if get_reference_result(reference).get('passed') is not True:raise ValueError('Existing reference failed; retain and diagnose before retry')
            else:
                print('START_REFERENCE',seed,flush=True)
                helper='run_plan_reference.py' if a.reference_mode=='planning_only' else 'run_reference.py'
                if run([str(job/'tools'/helper),'--job',str(job),'--seed',str(seed),'--output',str(reference)],ref_label):raise ValueError('Reference process failed')
            row['reference']=str(reference)
            cfg=bind(job,seed,reference,a.version)
            label=f'teacher-{seed}-{a.version}';destination=job/'runs'/label
            print('START_TEACHER',seed,flush=True)
            code=run([str(root/'tests/run_panda_teacher.py'),'--seed',str(seed),'--config',cfg,'--output',str(destination)],label)
            result=json.loads((destination/'result.json').read_text());row.update(teacher=str(destination),returncode=code,result=result)
            if code or result.get('passed') is not True:raise ValueError('Teacher comprehensive acceptance failed')
            row['passed']=True
        except Exception:row['error']=traceback.format_exc();print(row['error'],flush=True)
        finally:
            row['finished_at']=time.time()
            with (job/'runs'/f'progress-{a.seeds[0]}-{a.version}.json').open('w') as f:json.dump(rows,f,indent=2)
        print('DONE',seed,row['passed'],flush=True)
        if not row['passed']:break
    passed=len(rows)==len(a.seeds) and all(r['passed'] for r in rows)
    save(batch,dict(passed=passed,requested_seeds=a.seeds,rows=rows))
    return 0 if passed else 1

if __name__=='__main__':raise SystemExit(main())
