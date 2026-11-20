"""Freeze a scoped teacher-only variant and exact predeclared repair attempts."""
from pathlib import Path
import argparse,ast,copy,hashlib,json,os,sys
import yaml

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
def source(root):
    return {str(p.relative_to(root)):sha(p) for d in ('envs','envs_gen','scripts','tests','env_cfg','description')
            for p in sorted((root/d).rglob('*')) if p.is_file() and p.suffix in ('.py','.yml','.yaml','.json')}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--job',required=True);a=ap.parse_args();job=Path(a.job)
    oldroot=job/'src';root=job/'teacher-v4/src';frozen=json.loads((job/'source-freeze.json').read_text())
    if source(oldroot)!=frozen:raise ValueError('Original source changed')
    now=source(root);changed=sorted(k for k in set(frozen)|set(now) if frozen.get(k)!=now.get(k))
    allowed=sorted('tests/'+n+'.py' for n in ('panda_scripted_teacher','panda_teacher_evidence','run_panda_teacher',
                                             'tri_panda_policy_approach','panda_teacher_geometry','test_panda_teacher_geometry'))
    if changed!=allowed:raise ValueError('Unexpected variant source diff: '+str(changed))
    protected={}
    old=(oldroot/'tests/panda_teacher_evidence.py').read_text();new=(root/'tests/panda_teacher_evidence.py').read_text()
    old_nodes={n.name:ast.get_source_segment(old,n) for n in ast.parse(old).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    new_nodes={n.name:ast.get_source_segment(new,n) for n in ast.parse(new).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    for name,body in old_nodes.items():
        if name=='load_reference':continue
        if new_nodes.get(name)!=body:raise ValueError('Protected teacher validator changed: '+name)
        protected[name]=hashlib.sha256(body.encode()).hexdigest()
    save(job/'teacher-v4/source-freeze.json',now)
    save(job/'evidence/teacher-v4-source-diff.json',dict(passed=True,changed_files=changed,protected_functions_sha256=protected,
          original_source_sha256=sha(job/'source-freeze.json'),variant_source_sha256=sha(job/'teacher-v4/source-freeze.json'),
          production_environment_protocol_executor_unchanged=True))
    os.chdir(root);sys.path[:0]=[str(root),str(root/'tests'),str(job/'tools')]
    from scripts.panda_layout import validate_manifest,resolve
    from scripts.robot_config import load_task_config
    from panda_teacher_evidence import load_reference
    from reference_chain import verify_reference_chain
    planned=json.loads((job/'layouts.json').read_text());registrations={}
    for seed,version,parent,stride in ((2026111710,'v6','v5',75),(2026111711,'v3','v2',100)):
        label=f'teacher-{seed}-{version}';destination=job/'runs'/label
        original=job/'runs'/f'teacher-{seed}-{parent}-manifest.json'
        manifest=validate_manifest(json.loads(original.read_text()))
        assert manifest['teacher_stride']==stride and len(manifest['cases'])==1
        case=manifest['cases'][0]
        assert case['episode_seed']==seed and case['layout']==next(c['layout'] for c in planned['cases'] if c['episode_seed']==seed)
        verify_reference_chain(job/'runs'/f'reference-{seed}-v2',seed)
        mp=job/'runs'/(label+'-manifest.json');save(mp,manifest)
        config=yaml.safe_load((job/'runs'/f'stack_blocks_triarm_teacher20_{seed}_{parent}.yml').read_text())
        config['stack_layout_v1']['manifest']=str(mp);config['stack_layout_v1']['manifest_sha256']=sha(mp)
        config_name=job/'runs'/f'stack_blocks_triarm_teacher20_{seed}_{version}'
        with Path(str(config_name)+'.yml').open('x') as f:yaml.safe_dump(config,f,sort_keys=False)
        runtime,_=load_task_config('stack_blocks_triarm',str(config_name))
        runtime.update(seed=seed,now_ep_num=0,eval_mode=True,policy_contact_v2=True,need_plan=True,
                       save_data=False,collect_data=False,save_path=str(destination/'unused'),render_freq=0,eval_video_log=False)
        assert resolve(runtime)==case['layout']
        script,proof=load_reference(case,runtime['robot_metadata'],stride=stride)
        assert len([r for r in script if '_teacher_final_descent' in r])==3
        spec=dict(seed=seed,version=version,teacher_version='scripted-teacher-v4',source_root=str(root),
                  source_freeze=str(job/'teacher-v4/source-freeze.json'),source_freeze_sha256=sha(job/'teacher-v4/source-freeze.json'),
                  configuration=runtime,config=str(config_name),config_sha256=sha(str(config_name)+'.yml'),
                  manifest=str(mp),manifest_sha256=sha(mp),case=case,script=script,reference_proof=proof)
        registrations[str(destination)]=spec
        save(job/'runs'/(label+'-reference-check.json'),dict(passed=True,candidates=len(script),proof=proof))
    if source(oldroot)!=frozen or source(root)!=now:raise ValueError('Sources changed during preparation')
    save(job/'evidence/source-variants-v1.json',dict(format='teacher20_explicit_variants_v1',attempts=registrations))
    print(json.dumps(dict(passed=True,changed_files=changed,registered_attempts=list(registrations))),flush=True)

if __name__=='__main__':main()
