"""Preregistered 4x5 matrix: no substitutions, retries, or silent version changes.

Post-review robustness revision. This file was NOT substituted into the already
registered qualification-v1 run; that run retains its original ff75e87 launcher.
Any use of this revised launcher requires a fresh registration.
"""
import argparse,concurrent.futures,hashlib,json,os,subprocess,time
from pathlib import Path

BASE=Path('/mnt/yy2607004_hs/robotwin-triarm')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2)


def run_one_case(c,e,src,dst,inputs,*,runner=subprocess.run):
    out=dst/'runs'/c['id']/'attempt';parent=out.parent;start=time.time()
    code=None;audit_code=None;result={};errors=[]
    parent.mkdir(parents=True,exist_ok=False)
    cmd=['python3','-Bu',str(e/'qualification.py'),'run','--experiment',str(e),
         '--output',str(out),'--case',str(c['layout_seed']),'--slot',str(c['slot'])]
    with (parent/'launcher.log').open('x') as stream:
        try:
            code=runner(cmd,stdout=stream,stderr=subprocess.STDOUT).returncode
            if (out/'gate.json').exists():
                audit_code=runner(['/root/robotwin-runtime-20261024/venv/bin/python','-Bu',str(e/'audit_gate.py'),
                                   str(out),str(src)],stdout=stream,stderr=subprocess.STDOUT).returncode
            result=json.loads((out/'result.json').read_text())
            if not isinstance(result,dict):raise ValueError('Result must be a JSON object')
        except Exception as error:
            errors.append(repr(error));result={}
    unchanged=True
    for name,expected in inputs.items():
        try:
            if sha(name)!=expected:unchanged=False
        except Exception as error:
            unchanged=False;errors.append(repr(error))
    row=dict(**c,exit_code=code,audit_exit_code=audit_code,
             qualified=bool(code==0 and result.get('qualified') and audit_code==0 and unchanged and not errors),
             inputs_unchanged=unchanged,infrastructure_error='; '.join(errors) if errors else None,
             elapsed_s=time.time()-start,path=str(out))
    write(parent/'launch-result.json',row)
    return row


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','run']);p.add_argument('experiment',type=Path);p.add_argument('version')
    a=p.parse_args();e=a.experiment;dst=BASE/e.name/a.version;src=e/'runtime-src'
    registration=dst/'preregistration.json'
    if a.mode=='register':
        dst.mkdir(parents=True,exist_ok=False)
        files={str(p):sha(p) for directory in ('envs','envs_gen','scripts','tests','env_cfg','policy')
               for p in (src/directory).rglob('*') if p.is_file() and p.suffix in ('.py','.yml','.yaml','.json')}
        for p in [e/'qualification.py',e/'audit_gate.py',e/'supplemental_audit.py',e/'suite.py',BASE/'panda-history-20261120-R2/candidate/qpos.pt',
                  BASE/'panda-immediate-R8/history.npz',BASE/'panda-onpolicy-R13/layouts.json',BASE/'panda-onpolicy-R13/protocol.json',
                  BASE/'panda-rgbd-R30D/sensor.py',BASE/'panda-rgbd-R30BC/geometry.py',BASE/'panda-depth-pilot-R30/measure.py']:
            files[str(p)]=sha(p)
        for folder in (BASE/'panda-history-20261120-R2/candidate/tools',BASE/'panda-history-20261120-R2/candidate/upstream',src/'assets/embodiments/franka-panda'):
            for file in folder.rglob('*'):
                if file.is_file() and file.suffix in ('.py','.yml','.yaml','.urdf','.srdf') and file.name!='curobo_tmp.yml':files[str(file)]=sha(file)
        cases=[dict(id=f'{case}-r{rep}',layout_seed=case,repeat=rep,slot=case-2026112201)
               for rep in range(1,6) for case in range(2026112201,2026112205)]
        write(registration,dict(version=a.version,registered_unix=time.time(),cases=cases,inputs=files,
              comparison_label='共同 RGB-D 准备后的策略接管比较',
              repetitions='Five independent new processes/resets per same layout seed; not twenty distinct layouts',
              autonomous_budget=223,warmup_seed=42,prefix_max_requests=70,workers=4,
              qualification='20/20 gate + original timing + immutable source + independent causal handoff audit',
              gate='All three HELD, no pending/release adjustment, secure hold and staging completed, no release; last 100 physical steps HELD',
              failure_policy='Retain every result; no retries/substitution. Any revision requires new registration and all twenty cases.',
              frozen_for_this_matrix_only=True,user_freeze_and_three_model_run_authorized=False))
        print(registration);return
    r=json.loads(registration.read_text());assert len(r['cases'])==20
    changed=[name for name,h in r['inputs'].items() if sha(name)!=h]
    if changed:raise ValueError('Registered inputs changed: '+str(changed))
    write(dst/'started.json',dict(time=time.time(),registration_sha256=sha(registration)))
    def worker(slot):
        results=[]
        for c in r['cases']:
            if c['slot']!=slot:continue
            row=run_one_case(c,e,src,dst,r['inputs']);results.append(row);print(json.dumps(row),flush=True)
        return results
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        groups=list(pool.map(worker,[0,1,2,3]))
    by_id={v['id']:v for g in groups for v in g};rows=[by_id[c['id']] for c in r['cases']]
    write(dst/'summary.json',dict(registration_sha256=sha(registration),cases=rows,
          passed=sum(c['qualified'] for c in rows),total=20,qualified=all(c['qualified'] for c in rows),
          user_freeze_pending=True,model_comparisons_started=False))


if __name__=='__main__':main()
