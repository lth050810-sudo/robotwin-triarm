"""Independent exported-event, process and saved-physics audit helpers."""
from pathlib import Path
import gzip,hashlib,json,math

META=('instruction','goal_xy_m','sim_step','sim_time','physics_dt','contact','previous_result')
ARTIFACTS=('binding.json','result.json','timing.json','terminal.json','teacher-audit.json','physical_trace.json.gz','contact-events.json','progress.jsonl','decisions/manifest.json')
def plain(x):
    if hasattr(x,'tolist'):return x.tolist()
    raise TypeError(type(x).__name__)
def canonical(x):return json.dumps(x,sort_keys=True,allow_nan=False,default=plain,separators=(',',':'))
def action_kind(payload):
    if payload['kind']=='contact':return 'contact:'+'+'.join(sorted({r['op'] for r in payload['requests']}))
    return payload['kind']+':'+str(payload.get('action_type',''))
def expected_label(payload,obs,positive,encoder):
    encoded=encoder(payload,obs)
    if positive:return encoded
    return dict(kind=0,continuous=[0.]*48,continuous_valid=[False]*48,members=[False]*3,support=[False]*3,copy_pose=[False]*3,copy_grip=[False]*3,duration=0)
def check_export_record(record,index,source,metadata,label):
    if type(record.get('source_decision')) is not int or record['source_decision']!=index:raise ValueError('Export event order differs')
    if record.get('positive_label') is not source['positive_label']:raise ValueError('Export positive mask differs')
    if canonical(record.get('observation'))!=canonical(metadata):raise ValueError('Export public metadata differs')
    if canonical(record.get('label'))!=canonical(label):raise ValueError('Export action label differs')
    return True
def check_process_exit(evidence,command):
    clocks=[evidence.get(k) for k in ('started_at','finished_at')]
    if not (type(evidence.get('returncode')) is int and evidence['returncode']==0 and evidence.get('timed_out') is False and evidence.get('error') is None and evidence.get('command')==command and type(evidence.get('pid')) is int and evidence['pid']>0 and all(type(x) in (int,float) and math.isfinite(x) for x in clocks) and clocks[1]>=clocks[0]):
        raise ValueError('Missing/failed/timed-out/mismatched process completion')
    return True
def check_teacher_exit(path,source_root):
    path=Path(path);binding=json.loads((path/'binding.json').read_text());seed=binding['seed']
    command=['/root/robotwin-runtime-20261024/venv/bin/python','-u','-B',str(Path(source_root)/'tests/run_panda_teacher.py'),'--seed',str(seed),'--config',binding['configuration']['task_config'],'--output',str(path)]
    evidence=json.loads(path.with_name(path.name+'-exit.json').read_text())
    return check_process_exit(evidence,command)
def artifact_manifest(root):
    root=Path(root);result={}
    for name in ARTIFACTS:
        path=root/name
        if not path.is_file() or path.is_symlink():raise ValueError('Missing or linked teacher evidence '+name)
        data=path.read_bytes();result[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    return result
def seal_teacher(path,seal_path):
    from scripts.panda_learning import validate_decisions
    from scripts.experiment_acceptance import assess_timing
    from panda_teacher_evidence import assess_teacher
    path=Path(path);seal_path=Path(seal_path);before=artifact_manifest(path)
    if seal_path.exists():
        seal=json.loads(seal_path.read_text())
        if seal.get('format')!='teacher_evidence_seal_v1' or seal.get('passed') is not True or seal.get('source')!=str(path.resolve()) or seal.get('artifacts')!=before:raise ValueError('Sealed teacher evidence changed')
        return seal
    r=json.loads((path/'result.json').read_text());binding=json.loads((path/'binding.json').read_text());terminal=json.loads((path/'terminal.json').read_text());audit=json.loads((path/'teacher-audit.json').read_text());manifest=json.loads((path/'decisions/manifest.json').read_text())
    if r.get('passed') is not True or r.get('source_unchanged') is not True or binding['configuration']['domain_randomization']['random_table_height']!=0:raise ValueError('Teacher result/source/geometry not accepted')
    validation=validate_decisions(path/'decisions',require_full=True)
    rows=[json.loads((path/'decisions'/f'decision-{i:06d}.json').read_text()) for i in range(manifest['decisions'])]
    if audit['physics_calls']!=audit['end_step']-audit['initial_step'] or audit['physics_calls']!=sum(row['end_step']-row['observation_step'] for row in rows):raise ValueError('Recorded physics boundary differs')
    with gzip.open(path/'physical_trace.json.gz','rt') as f:trace=json.load(f)
    physical=assess_teacher(trace,rows,[h['label'] for h in audit['history']],terminal,dict(goal_xy=binding['layout']['stack_xy'],table_z=binding['layout']['configuration']['table_surface_z_m']),audit['initial_step'],audit['end_step'])
    if physical.get('passed') is not True or canonical(physical)!=canonical(r['physical']):raise ValueError('Saved physical evidence failed or differs from original acceptance')
    events=json.loads((path/'contact-events.json').read_text())
    if not isinstance(events,list) or not {'arm_0','arm_1','arm_2'}<={e.get('arm') for e in events}:raise ValueError('Missing three-arm contact events')
    timing=assess_timing(json.loads((path/'timing.json').read_text()),require_preflight=True)
    if not validation['passed'] or not timing['passed'] or terminal.get('pending') is not None or terminal.get('safety_abort'):raise ValueError('Full teacher gate failed')
    if before!=artifact_manifest(path):raise ValueError('Teacher evidence changed during revalidation')
    value=dict(format='teacher_evidence_seal_v1',passed=True,source=str(path.resolve()),artifacts=before,validation=validation,physical=physical,timing=timing,contact_events=len(events))
    seal_path.parent.mkdir(parents=True,exist_ok=True)
    with seal_path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False,default=plain)
    return value
