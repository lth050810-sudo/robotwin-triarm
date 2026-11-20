"""Freeze the reviewed single-candidate seed16 teacher variant."""
from pathlib import Path
import argparse,ast,copy,hashlib,json,os,sys
import yaml
from prepare_teacher_v4 import source,sha,save

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--job',required=True);a=ap.parse_args();job=Path(a.job)
    oldroot=job/'src';root=job/'teacher-coalesce-v2/src';frozen=json.loads((job/'source-freeze.json').read_text())
    if source(oldroot)!=frozen:raise ValueError('Original source changed')
    now=source(root);changed=sorted(k for k in set(frozen)|set(now) if frozen.get(k)!=now.get(k))
    allowed=sorted('tests/'+n+'.py' for n in ('panda_teacher_coalesce','test_panda_teacher_coalesce','panda_teacher_evidence','run_panda_teacher'))
    if changed!=allowed:raise ValueError('Unexpected coalescing source diff: '+str(changed))
    protected={};old=(oldroot/'tests/panda_teacher_evidence.py').read_text();new=(root/'tests/panda_teacher_evidence.py').read_text()
    nodes={n.name:ast.get_source_segment(new,n) for n in ast.parse(new).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    for n in ast.parse(old).body:
        if not isinstance(n,(ast.FunctionDef,ast.ClassDef)) or n.name=='load_reference':continue
        body=ast.get_source_segment(old,n)
        if nodes.get(n.name)!=body:raise ValueError('Protected validator changed')
        protected[n.name]=hashlib.sha256(body.encode()).hexdigest()
    fk_path=job/'evidence/seed16-coalesce-fk-analysis.json';fk=json.loads(fk_path.read_text())
    assert sha(fk_path)=='7e0562df0d8fd1676acf222aa3d039e1bfac68d2b5e3a1b2f462247c1c5e4edd'
    assert fk['all_inputs_unchanged_during_analysis']
    assert all(sha(path)==v['sha256'] for path,v in fk['inputs'].items())
    prefix_path=job/'evidence/seed16-coalesce-prefix-check.json';prefix=json.loads(prefix_path.read_text())
    assert sha(prefix_path)=='d0c3948045919b2e499516be5949b3ec1973f4a413d2db13a11cb88356c8e9ff'
    assert prefix['source_sha256']==now and prefix['all_inputs_and_source_unchanged_during_analysis']
    assert prefix['unchanged_prefix']['request_count']==90 and prefix['actual_loader_equals_pure_one_candidate_removal']
    assert prefix['static_candidates_before']==98 and prefix['static_candidates_after']==97
    assert all(sha(path)==v['sha256'] for path,v in prefix['inputs'].items())
    version_name='scripted-teacher-v3-coalesce-v2'
    if (oldroot/'tests/run_panda_teacher.py').read_text().replace('scripted-teacher-v3',version_name)!=(root/'tests/run_panda_teacher.py').read_text():
        raise ValueError('Runner has changes beyond declared teacher version')
    save(job/'teacher-coalesce-v2/source-freeze.json',now)
    save(job/'evidence/teacher-coalesce-v2-source-diff.json',dict(passed=True,changed_files=changed,protected_functions_sha256=protected,
          original_source_sha256=sha(job/'source-freeze.json'),variant_source_sha256=sha(job/'teacher-coalesce-v2/source-freeze.json'),
          prefix_evidence=str(prefix_path),prefix_sha256=sha(prefix_path)))
    os.chdir(root);sys.path[:0]=[str(root),str(root/'tests'),str(job/'tools')]
    from source_variants import frozen_layouts
    from scripts.panda_layout import validate_manifest,resolve
    from scripts.robot_config import load_task_config
    from panda_teacher_evidence import load_reference
    from reference_chain import verify_reference_chain
    planned=frozen_layouts(job);seed=2026111716;version='v3';label=f'teacher-{seed}-{version}';destination=job/'runs'/label
    original=job/'runs'/f'teacher-{seed}-v2-manifest.json';manifest=validate_manifest(json.loads(original.read_text()))
    assert manifest['teacher_stride']==100 and len(manifest['cases'])==1
    case=manifest['cases'][0]
    assert case['episode_seed']==seed and case['layout']==next(c['layout'] for c in planned['cases'] if c['episode_seed']==seed)
    verify_reference_chain(job/'runs'/f'reference-{seed}-v2',seed)
    mp=job/'runs'/(label+'-manifest.json');save(mp,manifest)
    config=yaml.safe_load((job/'runs'/f'stack_blocks_triarm_teacher20_{seed}_v2.yml').read_text())
    config['stack_layout_v1']['manifest']=str(mp);config['stack_layout_v1']['manifest_sha256']=sha(mp)
    config_name=job/'runs'/f'stack_blocks_triarm_teacher20_{seed}_{version}'
    with Path(str(config_name)+'.yml').open('x') as f:yaml.safe_dump(config,f,sort_keys=False)
    runtime,_=load_task_config('stack_blocks_triarm',str(config_name))
    runtime.update(seed=seed,now_ep_num=0,eval_mode=True,policy_contact_v2=True,need_plan=True,
                   save_data=False,collect_data=False,save_path=str(destination/'unused'),render_freq=0,eval_video_log=False)
    assert resolve(runtime)==case['layout']
    script,proof=load_reference(case,runtime['robot_metadata'],stride=100)
    prior=json.loads((job/'runs/teacher-2026111716-v2/binding.json').read_text())['script']
    assert script==[r for r in prior if r['label']!='top_transfer:10791'] and len(script)==len(prior)-1
    spec=dict(seed=seed,version=version,teacher_version=version_name,source_root=str(root),
              source_freeze=str(job/'teacher-coalesce-v2/source-freeze.json'),source_freeze_sha256=sha(job/'teacher-coalesce-v2/source-freeze.json'),
              configuration=runtime,config=str(config_name),config_sha256=sha(str(config_name)+'.yml'),
              manifest=str(mp),manifest_sha256=sha(mp),case=case,script=script,reference_proof=proof,
              offline_fk_evidence=str(fk_path),offline_fk_sha256=sha(fk_path),prefix_evidence=str(prefix_path),prefix_sha256=sha(prefix_path))
    save(job/'runs'/(label+'-reference-check.json'),dict(passed=True,candidates=len(script),proof=proof))
    if source(oldroot)!=frozen or source(root)!=now:raise ValueError('Sources changed during preparation')
    save(job/'evidence/source-coalesce-v2.json',dict(format='teacher20_explicit_variants_v1',attempts={str(destination):spec}))
    print(json.dumps(dict(passed=True,changed_files=changed,candidates=len(script),registered_attempt=str(destination))),flush=True)

if __name__=='__main__':main()
