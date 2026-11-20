"""Run one frozen, exact registered seed16 coalesced teacher attempt."""
from pathlib import Path
import argparse,json,os,resource,time,traceback
from prepare_teacher_v4 import source,sha,save
from process_evidence import run_recorded

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--gpu',required=True)
    p.add_argument('--seed',type=int,required=True);a=p.parse_args();job=Path(a.job)
    matches=[(path,spec) for path,spec in json.loads((job/'evidence/source-coalesce-v2.json').read_text())['attempts'].items() if spec['seed']==a.seed]
    if len(matches)!=1:raise ValueError('Require one explicitly registered repair attempt')
    path,spec=matches[0];destination=Path(path);root=Path(spec['source_root']);label=destination.name
    os.chdir(root);resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    def verify():
        if source(job/'src')!=json.loads((job/'source-freeze.json').read_text()):raise ValueError('Original source changed')
        if sha(spec['source_freeze'])!=spec['source_freeze_sha256'] or source(root)!=json.loads(Path(spec['source_freeze']).read_text()):raise ValueError('Variant source changed')
        if sha(spec['manifest'])!=spec['manifest_sha256'] or sha(spec['config']+'.yml')!=spec['config_sha256']:raise ValueError('Registered repair configuration changed')
    verify()
    if destination.exists() or (job/'runs'/f'batch-{a.seed}-{spec["version"]}.json').exists():raise ValueError('Repair attempt already exists')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',PYTHONUTF8='1',PYTHONPATH=str(root)+':'+str(root/'tests'))
    command=['/root/robotwin-runtime-20261024/venv/bin/python','-u','-B',str(root/'tests/run_panda_teacher.py'),'--seed',str(a.seed),'--config',spec['config'],'--output',str(destination)]
    row=dict(seed=a.seed,passed=False,started_at=time.time(),teacher=path,reference=str(job/'runs'/f'reference-{a.seed}-v2'),configuration_variant='teacher_v3_coalesce_one_transport_target')
    try:
        code=run_recorded(command,job/'runs'/(label+'.log'),job/'runs'/(label+'-exit.json'),cwd=root,env=env)
        verify();result=json.loads((destination/'result.json').read_text());binding=json.loads((destination/'binding.json').read_text())
        row.update(returncode=code,result=result)
        if (binding['configuration']!=spec['configuration'] or binding['script']!=spec['script']
                or binding['case']!=spec['case'] or binding['teacher_version']!=spec['teacher_version']):raise ValueError('Runtime differs from predeclared repair')
        if code or result.get('passed') is not True:raise ValueError('Teacher comprehensive acceptance failed')
        row['passed']=True
    except Exception:row['error']=traceback.format_exc();print(row['error'],flush=True)
    row['finished_at']=time.time()
    save(job/'runs'/f'batch-{a.seed}-{spec["version"]}.json',dict(passed=row['passed'],requested_seeds=[a.seed],rows=[row]))
    print(json.dumps(dict(passed=row['passed'],seed=a.seed)),flush=True)
    return 0 if row['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
