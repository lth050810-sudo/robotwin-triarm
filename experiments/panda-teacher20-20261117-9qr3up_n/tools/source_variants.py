"""Strict admission for the original source and explicitly registered repairs."""
from pathlib import Path
import hashlib,json,re

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())

def frozen_layouts(job):
    import yaml
    job=Path(job);relative='env_cfg/task_config/stack_blocks_triarm_collect20.yml'
    config=job/'src'/relative;manifest=job/'layouts.json'
    if sha(config)!=read(job/'source-freeze.json')[relative]:raise ValueError('Original layout anchor changed')
    anchor=yaml.safe_load(config.read_text())['stack_layout_v1']
    if anchor['manifest']!=str(manifest) or sha(manifest)!=anchor['manifest_sha256']:
        raise ValueError('Original frozen layouts changed')
    planned=read(manifest);seeds=list(range(2026111701,2026111717))
    if planned['execution_order']!=seeds or sorted(c['episode_seed'] for c in planned['cases'])!=seeds:
        raise ValueError('Original sixteen layout identities differ')
    return planned

def assert_approved_sources(job):
    from prepare_teacher_v4 import source
    job=Path(job)
    if source(job/'src')!=read(job/'source-freeze.json'):raise ValueError('Original frozen source changed')
    checked=set()
    for spec in registrations(job).values():
        _check_spec(job,spec)
        root=Path(spec['source_root'])
        if str(root) not in checked and source(root)!=read(spec['source_freeze']):raise ValueError('Registered variant source changed')
        checked.add(str(root))

def _check_spec(job,spec):
    versions={'scripted-teacher-v4':'teacher-v4','scripted-teacher-v3-coalesce-v1':'teacher-coalesce-v1',
              'scripted-teacher-v3-local-top-v1':'teacher-local-top-v1',
              'scripted-teacher-v3-local-base-v1':'teacher-local-base-v1',
              'scripted-teacher-v3-coalesce-v2':'teacher-coalesce-v2'}
    variant=versions.get(spec['teacher_version'])
    if variant is None:raise ValueError('Unknown registered teacher version')
    if (spec['source_root']!=str(job/variant/'src') or spec['source_freeze']!=str(job/variant/'source-freeze.json')
            or sha(spec['source_freeze'])!=spec['source_freeze_sha256']
            or sha(spec['config']+'.yml')!=spec['config_sha256'] or sha(spec['manifest'])!=spec['manifest_sha256']):
        raise ValueError('Unapproved or changed variant source/configuration')

def registrations(job):
    result={}
    for name in ('source-variants-v1.json','source-coalesce-v1.json','source-local-top-v1.json','source-local-base-v1.json','source-coalesce-v2.json'):
        path=Path(job)/'evidence'/name
        if not path.exists():continue
        data=read(path)
        if data.get('format')!='teacher20_explicit_variants_v1':raise ValueError('Unknown source registry')
        if set(result)&set(data['attempts']):raise ValueError('Duplicate source registration')
        result.update(data['attempts'])
    return result

def resolve_teacher_source(job,path):
    job=Path(job);path=Path(path)
    if path.parent!=job/'runs' or not re.fullmatch(r'teacher-[0-9]+-v[0-9]+',path.name):
        raise ValueError('Teacher attempt outside exact collection paths')
    binding=read(path/'binding.json')
    if binding.get('seed')!=int(path.name.split('-')[1]):raise ValueError('Teacher path and episode seed mismatch')
    spec=registrations(job).get(str(path))
    if spec is None:
        if binding.get('teacher_version')!='scripted-teacher-v3' or binding.get('source_sha256')!=read(job/'source-freeze.json'):
            raise ValueError('Unregistered teacher source variant')
        return job/'src'
    _check_spec(job,spec)
    if path.name!=f'teacher-{spec["seed"]}-{spec["version"]}':raise ValueError('Registered attempt identity mismatch')
    if any(binding.get(k)!=spec[k] for k in ('seed','teacher_version','configuration','script','case')):
        raise ValueError('Teacher runtime differs from explicit source/config registration')
    if binding.get('source_sha256')!=read(spec['source_freeze']):raise ValueError('Teacher variant source identity mismatch')
    return Path(spec['source_root'])
