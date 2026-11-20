"""Recheck full20 membership and export through the existing strict exporter."""
from pathlib import Path
import argparse,collections,hashlib,importlib.util,json,os,subprocess,sys

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)

def capture_export_anchors(job,paths):
    from source_variants import registrations
    anchors={job/'source-freeze.json',job/'production-baseline.json',job/'layouts.json',
             job/'evidence/original-four-anchors.json',job/'evidence/exporter-baseline.json'}
    anchors.update((job/'evidence').glob('source-*.json'))
    for spec in registrations(job).values():
        anchors.update((Path(spec['source_freeze']),Path(spec['config']+'.yml'),Path(spec['manifest'])))
    for path in paths:
        anchors.add(job/'evidence/teacher-seals'/(path.name+'.json'))
        anchors.add(path/'decisions/manifest.json')
        if path.parent==job/'runs':
            anchors.add(path.with_name(path.name+'-exit.json'))
            binding=json.loads((path/'binding.json').read_text())
            anchors.add(Path(binding['case']['reference']).parents[4]/'admission-seal.json')
    return {str(p):sha(p) for p in sorted(anchors)}

def final_input_recheck(job,paths,old,expected_new,tool_baseline,input_anchors):
    """Rebind mutable inputs to their original anchors after all export reads."""
    from source_variants import assert_approved_sources,resolve_teacher_source,frozen_layouts
    from panda_teacher_evidence import source_identity
    from dataset_audit import seal_teacher,check_teacher_exit
    from scripts.panda_learning import validate_decisions
    from reference_chain import verify_reference_chain
    if any(sha(p)!=digest for p,digest in input_anchors.items()):
        raise ValueError('Pre-export input anchors changed')
    assert_approved_sources(job)
    if source_identity('/root/robotwin-triarm/RoboTwin-src')!=json.loads((job/'production-baseline.json').read_text()):
        raise ValueError('Production source changed during export')
    if {p.name:sha(p) for p in (job/'tools').glob('*.py')}!=tool_baseline:
        raise ValueError('Collection/export audit tools changed during export')
    if {c['episode_seed']:c['layout'] for c in frozen_layouts(job)['cases']}!=expected_new:
        raise ValueError('Original layouts changed during export')
    for path in paths:
        if str(path) in old and {n:sha(path/n) for n in old[str(path)]}!=old[str(path)]:
            raise ValueError('Original teacher artifacts changed during export')
        seal_teacher(path,job/'evidence/teacher-seals'/(path.name+'.json'))
        validation=validate_decisions(path/'decisions',require_full=True)
        if validation.get('passed') is not True:raise ValueError('Source decisions changed during export')
        binding=json.loads((path/'binding.json').read_text())
        if binding['seed'] in expected_new:
            check_teacher_exit(path,resolve_teacher_source(job,path))
            verify_reference_chain(Path(binding['case']['reference']).parents[4],binding['seed'])
    if capture_export_anchors(job,paths)!=input_anchors:
        raise ValueError('Pre-export input anchor set changed during final verification')
    return dict(passed=True,episodes=len(paths),tools_sha256=tool_baseline,input_anchors_sha256=input_anchors,
                source_decision_artifacts_revalidated_after_export=True,original_layouts_and_sources_revalidated=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args();job=Path(a.job);root=job/'src'
    tool_baseline={p.name:sha(p) for p in (job/'tools').glob('*.py')}
    os.chdir(root);sys.path[:0]=[str(root),str(root/'tests')]
    from scripts.experiment_acceptance import assess_timing
    from scripts.panda_learning import validate_decisions
    from panda_teacher_evidence import source_identity
    from admission import validate_membership
    from reference_chain import verify_reference_chain
    from process_evidence import run_recorded
    from dataset_audit import META,action_kind,expected_label,check_export_record,check_teacher_exit,seal_teacher
    from source_variants import assert_approved_sources,resolve_teacher_source,frozen_layouts
    from geometry_audit import audit_teacher_geometry
    assert_approved_sources(job)
    import numpy as np
    oldjob=Path('/mnt/yy2607004_hs/robotwin-triarm/panda-dp-20261116-SayUOp')
    exporter_baseline=json.loads((job/'evidence/exporter-baseline.json').read_text())
    if any(sha(oldjob/'src'/name)!=h for name,h in exporter_baseline.items()):raise ValueError('Frozen exporter/codec changed')
    spec=importlib.util.spec_from_file_location('_teacher20_frozen_codec',oldjob/'src/policy/robofactory_dp_panda/codec.py')
    codec=importlib.util.module_from_spec(spec);spec.loader.exec_module(codec)
    if source_identity(root)!=json.loads((job/'source-freeze.json').read_text()):raise ValueError('Frozen source changed')
    if source_identity('/root/robotwin-triarm/RoboTwin-src')!=json.loads((job/'production-baseline.json').read_text()):raise ValueError('Production source changed')
    old=json.loads((job/'evidence/original-four-anchors.json').read_text())
    paths=[Path(v) for v in old]
    for path in paths:
        if {n:sha(path/n) for n in old[str(path)]}!=old[str(path)]:raise ValueError('Original teacher artifacts changed')
    planned=frozen_layouts(job);expected_new={c['episode_seed']:c['layout'] for c in planned['cases']}
    selected=[]
    for seed in planned['execution_order']:
        candidates=[]
        for path in sorted((job/'runs').glob(f'teacher-{seed}-v*')):
            if path.is_dir() and (path/'result.json').exists() and json.loads((path/'result.json').read_text()).get('passed') is True:
                check_teacher_exit(path,resolve_teacher_source(job,path));candidates.append(path)
        if len(candidates)!=1:raise ValueError(f'Require exactly one accepted teacher for {seed}, got {len(candidates)}')
        selected.extend(candidates)
    paths+=selected;rows=[];kinds=collections.Counter();refusals=collections.Counter()
    for path in paths:
        geometry_proof=audit_teacher_geometry(path)
        seal_teacher(path,job/'evidence/teacher-seals'/(path.name+'.json'))
        r=json.loads((path/'result.json').read_text());m=json.loads((path/'decisions/manifest.json').read_text());binding=json.loads((path/'binding.json').read_text());seed=binding['seed']
        timing=assess_timing(json.loads((path/'timing.json').read_text()),require_preflight=True)
        validation=validate_decisions(path/'decisions',require_full=True)
        terminal=json.loads((path/'terminal.json').read_text())
        if not (r['physical']['passed'] and terminal['physical_task_success'] and terminal['all_arms_home'] and terminal['pending'] is None and not terminal['safety_abort']):raise ValueError('Physical terminal rejected')
        if seed in expected_new:
            if binding['layout']!=expected_new[seed] or r['layout']!=expected_new[seed]:raise ValueError('New layout mismatch')
            resolve_teacher_source(job,path)
            ref=Path(binding['case']['reference']).parents[4]
            verify_reference_chain(ref,seed)
        counts=collections.Counter()
        for i in range(m['decisions']):
            d=json.loads((path/'decisions'/f'decision-{i:06d}.json').read_text());payload=d['payload']
            key=action_kind(payload)
            if d['positive_label']:kinds[key]+=1;counts[key]+=1
            else:refusals[str(d.get('feedback',{}).get('reason','unknown'))]+=1
        if sum(counts.values())!=r['positive_labels'] or m['decisions']!=r['requests']:raise ValueError('Episode counts mismatch')
        rows.append(dict(seed=seed,layout_id=r['layout']['layout_id'],passed=r['passed'] and validation['passed'],full=m['full_task_bc_candidate'],teacher=m['label_source']=='scripted_teacher',timing=timing['passed'],source=r['source_unchanged'],path=str(path),requests=r['requests'],positive_labels=r['positive_labels'],rejected_requests=r['rejected_requests'],positive_action_counts=dict(counts),teacher_version=binding['teacher_version'],geometry_audit=geometry_proof))
    validate_membership(rows,{0,20261114,20261115,20261116,*expected_new})
    input_anchors=capture_export_anchors(job,paths)
    write(job/'evidence/full20-admission.json',dict(passed=True,episodes=rows,positive_action_counts=dict(kinds),refusal_reasons=dict(refusals)))
    command=[str(oldjob/'venv/bin/python'),'-u','-B','-m','policy.robofactory_dp_panda.export','--output',str(job/'data20'),*[str(x/'decisions') for x in paths]]
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1');env.pop('PYTHONPATH',None)
    code=run_recorded(command,job/'evidence/export.log',job/'evidence/export-exit.json',cwd=oldjob/'src',env=env,timeout_s=3600)
    if code:raise ValueError('Strict export failed')
    if any(sha(oldjob/'src'/name)!=h for name,h in exporter_baseline.items()):raise ValueError('Exporter/codec changed during export')
    data=json.loads((job/'data20/manifest.json').read_text());total=positive=0
    if set(data)!={'schema','scope','episodes'} or data['schema']!='panda_dp_events_v1' or data['scope']!='development_overfit_not_generalization':raise ValueError('Export schema/scope differs')
    if len(data['episodes'])!=20:raise ValueError('Exported episode count mismatch')
    for episode,path,row in zip(data['episodes'],paths,rows):
        if episode['id']!=path.name or episode['split']!='train' or len(episode['records'])!=row['requests'] or episode['source_manifest_sha256']!=sha(path/'decisions/manifest.json'):raise ValueError('Export identity/count mismatch')
        for i,record in enumerate(episode['records']):
            target=Path(record['observation_file']);d=json.loads((path/'decisions'/f'decision-{i:06d}.json').read_text())
            issued=json.loads((path/'decisions'/f'decision-{i:06d}-request.json').read_text());metadata={k:issued['observation'][k] for k in META}
            if target!=job/'data20'/episode['id']/f'decision-{i:06d}.npz' or target.is_symlink():raise ValueError('Export observation path differs')
            if sha(target)!=record['observation_sha256'] or record['positive_label']!=d['positive_label']:raise ValueError('Export integrity/label mismatch')
            if set(record['observation'])!={'instruction','goal_xy_m','sim_step','sim_time','physics_dt','contact','previous_result'}:raise ValueError('Unexpected model metadata')
            with np.load(target,allow_pickle=False) as dst,np.load(path/'decisions'/f'decision-{i:06d}.npz',allow_pickle=False) as src:
                if set(dst.files)!={'head_camera','left_camera','right_camera','third_camera','state','control_target','ee'} or any(not np.array_equal(dst[n],src[n]) for n in dst.files):raise ValueError('Exported observation changed')
                label=expected_label(d['payload'],dict(metadata,control_target=src['control_target'],ee=src['ee']),d['positive_label'],codec.encode_payload)
            check_export_record(record,i,d,metadata,label)
            total+=1;positive+=d['positive_label']
    final_guard=final_input_recheck(job,paths,old,expected_new,tool_baseline,input_anchors)
    if any(sha(oldjob/'src'/name)!=h for name,h in exporter_baseline.items()):raise ValueError('Exporter changed during final comparison')
    write(job/'evidence/final-input-recheck.json',final_guard)
    write(job/'evidence/final-results.json',dict(passed=True,complete_episodes=20,new_complete_episodes=16,requests=total,positive_labels=positive,rejected_requests=total-positive,manifest=str(job/'data20/manifest.json'),manifest_sha256=sha(job/'data20/manifest.json'),episodes=rows,positive_action_counts=dict(kinds),exporter_source_sha256=exporter_baseline,post_export_input_recheck=True,scope='development training data only; no model training or held-out evaluation'))
    print(json.dumps(dict(passed=True,episodes=20,requests=total,positive=positive)),flush=True)

if __name__=='__main__':main()
