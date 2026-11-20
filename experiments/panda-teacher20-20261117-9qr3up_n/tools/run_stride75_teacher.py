"""Run the prevalidated seed10 configuration with the unchanged native teacher."""
from pathlib import Path
import argparse,json,os,resource,time,traceback
from collect_batch import assert_frozen,sha,save
from process_evidence import run_recorded

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--gpu',required=True);a=p.parse_args()
    job=Path(a.job);root=job/'src';os.chdir(root);resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    spec=json.loads((job/'evidence/seed10-stride75-configuration.json').read_text())
    assert spec['passed'] is True and spec['seed']==2026111710 and spec['version']=='v5'
    assert sha(spec['manifest'])==spec['manifest_sha256'] and sha(spec['config']+'.yml')==spec['config_sha256']
    assert not (job/'runs/batch-2026111710-v5.json').exists()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',PYTHONUTF8='1',PYTHONPATH=str(root)+':'+str(root/'tests'))
    label='teacher-2026111710-v5';destination=job/'runs'/label
    command=['/root/robotwin-runtime-20261024/venv/bin/python','-u','-B',str(root/'tests/run_panda_teacher.py'),'--seed','2026111710','--config',spec['config'],'--output',str(destination)]
    row=dict(seed=2026111710,passed=False,started_at=time.time(),teacher=str(destination),reference=str(job/'runs/reference-2026111710-v2'),configuration_variant='teacher_stride_75')
    try:
        assert_frozen(job)
        code=run_recorded(command,job/'runs'/(label+'.log'),job/'runs'/(label+'-exit.json'),cwd=root,env=env)
        assert_frozen(job)
        assert sha(spec['manifest'])==spec['manifest_sha256'] and sha(spec['config']+'.yml')==spec['config_sha256']
        result=json.loads((destination/'result.json').read_text());row.update(returncode=code,result=result)
        if code or result.get('passed') is not True:raise ValueError('Teacher comprehensive acceptance failed')
        row['passed']=True
    except Exception:row['error']=traceback.format_exc();print(row['error'],flush=True)
    row['finished_at']=time.time()
    save(job/'runs/batch-2026111710-v5.json',dict(passed=row['passed'],requested_seeds=[2026111710],rows=[row]))
    print(json.dumps(dict(passed=row['passed'],seed=2026111710)),flush=True)
    return 0 if row['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
