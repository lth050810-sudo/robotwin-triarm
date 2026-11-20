"""Verify existing native artifact chains before assigning teacher references."""
from pathlib import Path
import hashlib,json

def get_reference_result(reference):
    reference=Path(reference);review=reference/'acceptance-review.json'
    if not review.exists():return json.loads((reference/'result.json').read_text())
    value=json.loads(review.read_text())
    if value.get('format')!='reference_acceptance_review_v1' or not value.get('anchors'):raise ValueError('Invalid acceptance review')
    for name,expected in value['anchors'].items():
        path=reference/name
        if Path(name).is_absolute() or '..' in Path(name).parts or not path.resolve().is_relative_to(reference.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('Reviewed reference evidence changed')
    return value['result']

def verify_phase_chain(directory,expected):
    from envs.task_support.stack_blocks_triarm.collection_artifacts import verify_files
    actual=json.loads((Path(directory)/'phase-manifest.json').read_text())
    if expected.get('completed') is not True or actual!=expected:raise ValueError('Phase differs from original run acceptance')
    verify_files(directory,expected['artifacts'])
    return True

def verify_reference_chain(reference,seed):
    from envs.task_support.stack_blocks_triarm.collection_artifacts import verify_files
    from scripts.experiment_acceptance import assess,assess_timing
    reference=Path(reference);collection=reference/'collection'
    timing=json.loads((reference/'timing.json').read_text())
    result=get_reference_result(reference)
    if result.get('reference_mode')=='planning_only':
        report=json.loads((collection/'reference-plan.json').read_text())
        if report.get('format')!='teacher_reference_planning_v1' or report.get('seed')!=seed or report.get('passed') is not True or report.get('source_unchanged') is not True or report['phase'].get('passed') is not True or result.get('passed') is not True or result.get('seed')!=seed or not assess_timing(timing,require_preflight=True)['passed']:
            raise ValueError('Native planning reference not accepted')
        verify_phase_chain(collection/'episodes'/f'seed_{seed}'/'panda-evidence/planning',report['phase']['panda_collection'])
        if json.loads((reference/'planning-quality.json').read_text()).get('passed') is not True:raise ValueError('Planning motion quality failed')
        paths=[reference/'result.json',reference/'timing.json',reference/'planning-quality.json',collection/'reference-plan.json']
        return seal_anchors(reference,paths)
    run=json.loads((collection/'run.json').read_text())
    if run.get('seeds')!=[seed] or not assess(run,timing)['passed'] or not assess_timing(timing,require_preflight=True)['passed']:
        raise ValueError('Original reference collection/timing acceptance failed')
    episode=collection/'episodes'/f'seed_{seed}'
    row=run['episodes'][0]
    if row['seed']!=seed:raise ValueError('Reference seed differs')
    for phase in ('planning','replay'):
        verify_phase_chain(episode/'panda-evidence'/phase,row['phases'][phase]['panda_collection'])
        if json.loads((reference/(phase+'-quality.json')).read_text()).get('passed') is not True:raise ValueError('Reference motion quality failed')
    data=json.loads((episode/'panda-data-manifest.json').read_text())
    if data.get('passed') is not True:raise ValueError('Reference data validation failed')
    verify_files(episode,data['artifacts'])
    paths=[reference/'result.json',reference/'timing.json',reference/'planning-quality.json',reference/'replay-quality.json',collection/'run.json',episode/'panda-data-manifest.json']
    if (reference/'acceptance-review.json').exists():paths.append(reference/'acceptance-review.json')
    return seal_anchors(reference,paths)

def seal_anchors(reference,paths):
    seal={str(p.relative_to(reference)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    destination=reference/'admission-seal.json'
    if destination.exists():
        if json.loads(destination.read_text())!=seal:raise ValueError('Reference acceptance anchors changed')
    else:
        with destination.open('x') as f:json.dump(seal,f,indent=2)
    return seal
