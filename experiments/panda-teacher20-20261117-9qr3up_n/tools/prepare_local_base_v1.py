"""Freeze seed14's two existing nominal endpoints and exact original prefix."""
from pathlib import Path
import argparse,ast,copy,hashlib,json,os,sys
import yaml
from prepare_teacher_v4 import source,sha,save

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--job',required=True);a=ap.parse_args();job=Path(a.job)
    oldroot=job/'src';root=job/'teacher-local-base-v1/src';frozen=json.loads((job/'source-freeze.json').read_text())
    if source(oldroot)!=frozen:raise ValueError('Original source changed')
    now=source(root);changed=sorted(k for k in set(frozen)|set(now) if frozen.get(k)!=now.get(k))
    allowed=sorted('tests/'+n+'.py' for n in ('panda_scripted_teacher','panda_teacher_evidence','run_panda_teacher',
                    'panda_teacher_geometry','panda_teacher_local_base','test_panda_teacher_local_base'))
    if changed!=allowed:raise ValueError('Unexpected local-base source diff: '+str(changed))
    old=(oldroot/'tests/panda_teacher_evidence.py').read_text();new=(root/'tests/panda_teacher_evidence.py').read_text();protected={}
    nodes={n.name:ast.get_source_segment(new,n) for n in ast.parse(new).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    for n in ast.parse(old).body:
        if not isinstance(n,(ast.FunctionDef,ast.ClassDef)) or n.name=='load_reference':continue
        body=ast.get_source_segment(old,n)
        if nodes.get(n.name)!=body:raise ValueError('Protected validator changed')
        protected[n.name]=hashlib.sha256(body.encode()).hexdigest()
    prefix_path=job/'evidence/seed14-local-base-prefix-check-v2.json';prefix=json.loads(prefix_path.read_text())
    assert sha(prefix_path)=='665bf289dadf5cf0d45686952d8ef17b50942c48449828c1d2fc8debe5c4af27'
    assert prefix['all_inputs_and_source_unchanged_during_analysis'] and prefix['all_static_templates_equal_after_annotation_removal']
    assert prefix['unchanged_prefix']['request_count']==41 and prefix['first_changed_boundary']['index']==41
    assert all(r['exact_payload_and_label_equal'] for r in prefix['unchanged_prefix']['comparisons'])
    assert all(sha(path)==v['sha256'] for path,v in prefix['inputs'].items())
    os.chdir(root);sys.path[:0]=[str(root),str(root/'tests'),str(job/'tools')]
    from source_variants import frozen_layouts
    from scripts.panda_layout import validate_manifest,resolve
    from scripts.robot_config import load_task_config
    from panda_teacher_evidence import load_reference
    from reference_chain import verify_reference_chain
    planned=frozen_layouts(job);seed=2026111714;version='v3';label=f'teacher-{seed}-{version}';destination=job/'runs'/label
    manifest=validate_manifest(json.loads((job/'runs/teacher-2026111714-v2-manifest.json').read_text()))
    assert manifest['teacher_stride']==100 and len(manifest['cases'])==1
    case=manifest['cases'][0]
    assert case['episode_seed']==seed and case['layout']==next(c['layout'] for c in planned['cases'] if c['episode_seed']==seed)
    verify_reference_chain(job/'runs'/f'reference-{seed}-v2',seed)
    mp=job/'runs'/(label+'-manifest.json');name=job/'runs'/f'stack_blocks_triarm_teacher20_{seed}_{version}'
    freeze=job/'teacher-local-base-v1/source-freeze.json';registry=job/'evidence/source-local-base-v1.json'
    diff=job/'evidence/teacher-local-base-v1-source-diff.json';check=job/'runs'/(label+'-reference-check.json')
    for p in (destination,mp,Path(str(name)+'.yml'),freeze,registry,diff,check):
        if p.exists():raise ValueError('Preparation destination already exists: '+str(p))
    save(mp,manifest)
    config=yaml.safe_load((job/'runs/stack_blocks_triarm_teacher20_2026111714_v2.yml').read_text())
    config['stack_layout_v1']['manifest']=str(mp);config['stack_layout_v1']['manifest_sha256']=sha(mp)
    with Path(str(name)+'.yml').open('x') as f:yaml.safe_dump(config,f,sort_keys=False)
    runtime,_=load_task_config('stack_blocks_triarm',str(name))
    runtime.update(seed=seed,now_ep_num=0,eval_mode=True,policy_contact_v2=True,need_plan=True,
                   save_data=False,collect_data=False,save_path=str(destination/'unused'),render_freq=0,eval_video_log=False)
    assert resolve(runtime)==case['layout']
    script,proof=load_reference(case,runtime['robot_metadata'],stride=100)
    oldscript=json.loads((job/'runs/teacher-2026111714-v2/binding.json').read_text())['script'];plain=copy.deepcopy(script)
    marked=[r for r in script if '_teacher_final_descent' in r]
    assert len(script)==97 and [r['label'] for r in marked]==['place_0:6595','place_0:6613']
    assert [r['_teacher_final_descent'] for r in marked]==[0,0] and [r['_teacher_nominal_fraction'] for r in marked]==[.5,1.]
    for row in plain:row.pop('_teacher_final_descent',None);row.pop('_teacher_nominal_fraction',None)
    assert plain==oldscript
    if source(oldroot)!=frozen or source(root)!=now:raise ValueError('Sources changed during preparation')
    save(freeze,now)
    save(diff,dict(passed=True,changed_files=changed,protected_functions_sha256=protected,
          original_source_sha256=sha(job/'source-freeze.json'),variant_source_sha256=sha(freeze),
          preserved_prefix_evidence=str(prefix_path),preserved_prefix_sha256=sha(prefix_path)))
    spec=dict(seed=seed,version=version,teacher_version='scripted-teacher-v3-local-base-v1',source_root=str(root),
              source_freeze=str(freeze),source_freeze_sha256=sha(freeze),configuration=runtime,config=str(name),
              config_sha256=sha(str(name)+'.yml'),manifest=str(mp),manifest_sha256=sha(mp),
              case=case,script=script,reference_proof=proof,prefix_evidence=str(prefix_path),prefix_sha256=sha(prefix_path))
    save(check,dict(passed=True,candidates=len(script),proof=proof))
    save(registry,dict(format='teacher20_explicit_variants_v1',attempts={str(destination):spec}))
    print(json.dumps(dict(passed=True,changed_files=changed,candidates=len(script),registered_attempt=str(destination))),flush=True)

if __name__=='__main__':main()
