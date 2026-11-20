"""Prepare one explicit configuration-only retry; frozen layouts/source stay intact."""
from pathlib import Path
import argparse,copy,json,os,sys
import yaml
from collect_batch import assert_frozen,sha,save
from reference_chain import verify_reference_chain

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args()
    job=Path(a.job);root=job/'src';os.chdir(root);sys.path[:0]=[str(root),str(root/'tests')]
    from scripts.panda_layout import validate_manifest,resolve
    from scripts.robot_config import load_task_config
    from panda_teacher_evidence import load_reference
    assert_frozen(job);seed=2026111710
    original=job/'runs/teacher-2026111710-v3-manifest.json'
    before=validate_manifest(json.loads(original.read_text()));after=copy.deepcopy(before)
    assert before['teacher_stride']==100
    after['teacher_stride']=50
    assert {k:v for k,v in before.items() if k!='teacher_stride'}=={k:v for k,v in after.items() if k!='teacher_stride'}
    assert len(after['cases'])==1 and after['cases'][0]['episode_seed']==seed
    frozen=json.loads((job/'layouts.json').read_text())
    assert after['cases'][0]['layout']==next(c['layout'] for c in frozen['cases'] if c['episode_seed']==seed)
    ref=job/'runs/reference-2026111710-v2';verify_reference_chain(ref,seed)
    manifest=job/'runs/teacher-2026111710-v4-manifest.json';save(manifest,validate_manifest(after))
    oldcfg=job/'runs/stack_blocks_triarm_teacher20_2026111710_v3.yml'
    config=yaml.safe_load(oldcfg.read_text());config['stack_layout_v1']['manifest']=str(manifest)
    config['stack_layout_v1']['manifest_sha256']=sha(manifest)
    name=job/'runs/stack_blocks_triarm_teacher20_2026111710_v4'
    with Path(str(name)+'.yml').open('x') as f:yaml.safe_dump(config,f,sort_keys=False)
    runtime,_=load_task_config('stack_blocks_triarm',str(name));runtime['seed']=seed
    assert resolve(runtime)==after['cases'][0]['layout']
    oldscript,_=load_reference(after['cases'][0],runtime['robot_metadata'],stride=100)
    script,proof=load_reference(after['cases'][0],runtime['robot_metadata'],stride=50)
    assert [x for x in oldscript if x['kind']=='contact']==[x for x in script if x['kind']=='contact']
    assert all(x in script for x in oldscript)
    assert_frozen(job)
    save(job/'runs/teacher-2026111710-v4-reference-check.json',dict(passed=True,candidates=len(script),proof=proof))
    save(job/'evidence/seed10-stride50-configuration.json',dict(passed=True,seed=seed,version='v4',
        config=str(name),manifest=str(manifest),manifest_sha256=sha(manifest),config_sha256=sha(str(name)+'.yml'),
        parent_manifest=str(original),parent_manifest_sha256=sha(original),changed={'teacher_stride':[100,50]},
        candidates_before=len(oldscript),candidates_after=len(script),all_old_candidates_retained=True,
        contact_templates_unchanged=True,scope='Configuration-only diagnosis; no physical success or bug-fix claim. All native acceptance gates remain mandatory.'))
    print(json.dumps(dict(passed=True,config=str(name),candidates=len(script))))

if __name__=='__main__':main()
