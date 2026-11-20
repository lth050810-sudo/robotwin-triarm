"""Freeze seed10's single local top endpoint replacement and preserved prefix."""
from pathlib import Path
import argparse,ast,copy,hashlib,json,os,sys
import yaml
from prepare_teacher_v4 import source,sha,save

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--job',required=True);a=ap.parse_args();job=Path(a.job)
    oldroot=job/'src';root=job/'teacher-local-top-v1/src';frozen=json.loads((job/'source-freeze.json').read_text())
    if source(oldroot)!=frozen:raise ValueError('Original source changed')
    now=source(root);changed=sorted(k for k in set(frozen)|set(now) if frozen.get(k)!=now.get(k))
    allowed=sorted('tests/'+n+'.py' for n in ('panda_scripted_teacher','panda_teacher_evidence','run_panda_teacher',
                    'panda_teacher_geometry','panda_teacher_local_top','test_panda_teacher_local_top'))
    if changed!=allowed:raise ValueError('Unexpected local-top source diff: '+str(changed))
    old=(oldroot/'tests/panda_teacher_evidence.py').read_text();new=(root/'tests/panda_teacher_evidence.py').read_text();protected={}
    nodes={n.name:ast.get_source_segment(new,n) for n in ast.parse(new).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    for n in ast.parse(old).body:
        if not isinstance(n,(ast.FunctionDef,ast.ClassDef)) or n.name=='load_reference':continue
        body=ast.get_source_segment(old,n)
        if nodes.get(n.name)!=body:raise ValueError('Protected validator changed')
        protected[n.name]=hashlib.sha256(body.encode()).hexdigest()
    prefix_path=job/'evidence/seed10-local-top-prefix-check.json';prefix=json.loads(prefix_path.read_text())
    assert prefix['passed'] and prefix['matched_payloads']==prefix['matched_labels']==126 and prefix['next_template']['annotation']==2
    assert all(sha(path)==digest for path,digest in prefix['teacher_files_sha256'].items())
    save(job/'teacher-local-top-v1/source-freeze.json',now)
    save(job/'evidence/teacher-local-top-v1-source-diff.json',dict(passed=True,changed_files=changed,protected_functions_sha256=protected,
          original_source_sha256=sha(job/'source-freeze.json'),variant_source_sha256=sha(job/'teacher-local-top-v1/source-freeze.json'),
          preserved_prefix_evidence=str(prefix_path),preserved_prefix_sha256=sha(prefix_path)))
    os.chdir(root);sys.path[:0]=[str(root),str(root/'tests'),str(job/'tools')]
    from source_variants import frozen_layouts
    from scripts.panda_layout import validate_manifest,resolve
    from scripts.robot_config import load_task_config
    from panda_teacher_evidence import load_reference
    from reference_chain import verify_reference_chain
    planned=frozen_layouts(job);seed=2026111710;version='v7';label=f'teacher-{seed}-{version}';destination=job/'runs'/label
    manifest=validate_manifest(json.loads((job/'runs/teacher-2026111710-v5-manifest.json').read_text()))
    assert manifest['teacher_stride']==75 and len(manifest['cases'])==1
    case=manifest['cases'][0]
    assert case['episode_seed']==seed and case['layout']==next(c['layout'] for c in planned['cases'] if c['episode_seed']==seed)
    verify_reference_chain(job/'runs'/f'reference-{seed}-v2',seed)
    mp=job/'runs'/(label+'-manifest.json');save(mp,manifest)
    config=yaml.safe_load((job/'runs/stack_blocks_triarm_teacher20_2026111710_v5.yml').read_text())
    config['stack_layout_v1']['manifest']=str(mp);config['stack_layout_v1']['manifest_sha256']=sha(mp)
    name=job/'runs'/f'stack_blocks_triarm_teacher20_{seed}_{version}'
    with Path(str(name)+'.yml').open('x') as f:yaml.safe_dump(config,f,sort_keys=False)
    runtime,_=load_task_config('stack_blocks_triarm',str(name))
    runtime.update(seed=seed,now_ep_num=0,eval_mode=True,policy_contact_v2=True,need_plan=True,
                   save_data=False,collect_data=False,save_path=str(destination/'unused'),render_freq=0,eval_video_log=False)
    assert resolve(runtime)==case['layout']
    script,proof=load_reference(case,runtime['robot_metadata'],stride=75)
    oldscript=json.loads((job/'runs/teacher-2026111710-v5/binding.json').read_text())['script'];plain=copy.deepcopy(script)
    marked=[r for r in script if '_teacher_final_descent' in r]
    assert len(marked)==1 and marked[0]['_teacher_final_descent']==2 and marked[0]['label']=='place_2:11493'
    for row in plain:row.pop('_teacher_final_descent',None)
    assert plain==oldscript
    spec=dict(seed=seed,version=version,teacher_version='scripted-teacher-v3-local-top-v1',source_root=str(root),
              source_freeze=str(job/'teacher-local-top-v1/source-freeze.json'),source_freeze_sha256=sha(job/'teacher-local-top-v1/source-freeze.json'),
              configuration=runtime,config=str(name),config_sha256=sha(str(name)+'.yml'),manifest=str(mp),manifest_sha256=sha(mp),
              case=case,script=script,reference_proof=proof,prefix_evidence=str(prefix_path),prefix_sha256=sha(prefix_path))
    save(job/'runs'/(label+'-reference-check.json'),dict(passed=True,candidates=len(script),proof=proof))
    if source(oldroot)!=frozen or source(root)!=now:raise ValueError('Sources changed during preparation')
    save(job/'evidence/source-local-top-v1.json',dict(format='teacher20_explicit_variants_v1',attempts={str(destination):spec}))
    print(json.dumps(dict(passed=True,changed_files=changed,candidates=len(script),registered_attempt=str(destination))),flush=True)

if __name__=='__main__':main()
