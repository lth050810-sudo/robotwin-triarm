"""Export independently revalidated teacher suffixes with unsupervised prefixes."""
import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from recovery_acceptance import origin_mask,require_recovery_evidence,assess_recovery
from recovery_seal import verify_seal,verify_audit_results

CAMERAS=('head_camera','left_camera','right_camera','third_camera')
META=('instruction','goal_xy_m','sim_step','sim_time','physics_dt','contact','previous_result')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_model_request(root,row,issued,entry,arrays):
    from policy.robofactory_dp_panda.codec import decode_payload
    path=Path(root)/f"prediction-{row['index']:06d}.json"
    if not path.is_file() or sha(path)!=entry.get('prediction_sha256'):
        raise ValueError('Missing/changed model prediction evidence')
    prediction=json.loads(path.read_text())
    observation=dict(issued['observation'],control_target=arrays['control_target'],ee=arrays['ee'])
    if (prediction.get('observation_step')!=observation['sim_step']
            or decode_payload(prediction['prediction'],observation)!=row['payload']):
        raise ValueError('Raw model prediction differs from actual prefix request')


def verify_teacher_requests(root,script,handoff,rows,issued,ledger):
    from recovery_teacher import make_recovery_teacher
    first=handoff['model_index']+1
    teacher,start=make_recovery_teacher(script,issued[first]['observation'])
    if start!=handoff['reference_start'] or script[start]['label']!=handoff['reference_label']:
        raise ValueError('Teacher recovery candidate differs from bound reference')
    # Replay only the pure teacher client, never the environment.
    for i in range(first,len(rows)):
        with np.load(Path(root)/'decisions'/rows[i]['observation_file'],allow_pickle=False) as arrays:
            observation=dict(issued[i]['observation'],control_target=arrays['control_target'].tolist(),ee=arrays['ee'].tolist())
        expected=teacher.choose(observation)
        if expected!=rows[i]['payload'] or teacher.label!=ledger[i].get('teacher_label'):
            raise ValueError('A purported teacher action differs from the actual bound teacher choice')


def recovery_record(row,issued,arrays,positive,destination):
    from policy.robofactory_dp_panda.codec import encode_payload
    metadata={key:copy.deepcopy(issued['observation'][key]) for key in META}
    selected={key:arrays[key] for key in (*CAMERAS,'state','control_target','ee')}
    for camera in CAMERAS:
        if selected[camera].shape!=(240,320,3) or selected[camera].dtype!=np.uint8:raise ValueError('Unexpected camera data')
    public=dict(metadata,control_target=selected['control_target'],ee=selected['ee'])
    if positive:
        label=encode_payload(row['payload'],public)
        label={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in label.items()}
    else:
        label=dict(kind=0,continuous=[0.]*48,continuous_valid=[False]*48,members=[False]*3,support=[False]*3,
                   copy_pose=[False]*3,copy_grip=[False]*3,duration=0)
    with Path(destination).open('xb') as f:np.savez_compressed(f,**selected)
    return dict(observation_file=str(Path(destination).resolve()),observation_sha256=sha(destination),observation=metadata,
                positive_label=bool(positive),label=label,source_decision=row['index'])


def validate_recovery_run(root,source):
    root=Path(root).resolve();source=Path(source).resolve()
    report=json.loads((root/'result.json').read_text())
    if report.get('passed') is not True:raise ValueError('Recovery collection did not pass')
    require_recovery_evidence(report)
    seal_path=root.parent/'evidence'/f'{root.name}-completion-seal.json'
    verify_seal(root,seal_path)
    for filename,key in [('binding.json','binding_sha256'),('handoff.json','handoff_sha256'),('controllers.jsonl','controllers_sha256')]:
        if report.get(key)!=sha(root/filename):raise ValueError('Changed recovery evidence: '+filename)
    sys.path[:0]=[str(source),str(source/'tests')]
    from scripts.panda_learning import validate_decisions,model_reason
    from scripts.experiment_acceptance import assess_timing
    from panda_teacher_evidence import source_identity
    binding=json.loads((root/'binding.json').read_text());handoff=json.loads((root/'handoff.json').read_text())
    if (binding.get('mode')!='model_then_recovery_teacher' or binding.get('model_variant')!='raw_membership' or binding['case']['split']!='development'
            or source_identity(source)!=binding['native_source_sha256']
            or any(sha(path)!=digest for path,digest in binding['collector_adapter_sha256'].items())):
        raise ValueError('Recovery sources/layout changed or are not development data')
    causal=validate_decisions(root/'decisions')
    manifest=json.loads((root/'decisions/manifest.json').read_text())
    if manifest!=report['manifest']:raise ValueError('Result does not bind actual decision manifest')
    rows=[json.loads((root/'decisions'/f'decision-{i:06d}.json').read_text()) for i in range(manifest['decisions'])]
    issued=[json.loads((root/'decisions'/f'decision-{i:06d}-request.json').read_text()) for i in range(len(rows))]
    ledger=[json.loads(line) for line in (root/'controllers.jsonl').read_text().splitlines()]
    mask=origin_mask(rows,ledger,root/'decisions',handoff['model_index'])
    first=handoff['model_index']+1
    for i in range(first):
        with np.load(root/'decisions'/rows[i]['observation_file'],allow_pickle=False) as arrays:
            verify_model_request(root,rows[i],issued[i],ledger[i],arrays)
    if (handoff['trigger_decision_sha256']!=sha(root/'decisions'/f'decision-{first-1:06d}.json')
            or handoff['reference_binding_sha256']!=sha(root/'binding.json')
            or handoff['sim_step']!=rows[first]['observation_step']):
        raise ValueError('Handoff not bound to actual causal trigger')
    for i in range(1,len(rows)):
        previous=rows[i-1]['feedback']
        expected=None if previous is None else {k:copy.deepcopy(previous.get(k)) for k in ('accepted','executed_steps','sim_step','sim_time','safety_abort','reason')}
        if expected is not None:expected['reason']=model_reason(previous.get('reason'))
        if issued[i]['observation']['previous_result']!=expected:raise ValueError('Recorded public feedback differs from actual preceding request')
    verify_teacher_requests(root,binding['script'],handoff,rows,issued,ledger)
    with gzip.open(root/'physical_trace.json.gz','rt') as f:trace=json.load(f)
    geometry=dict(goal_xy=binding['layout']['stack_xy'],table_z=binding['layout']['configuration']['table_surface_z_m'])
    physical=assess_recovery(trace,rows,ledger,report['terminal'],geometry,rows[0]['observation_step'],rows[-1]['end_step'],report['recorded_physics_calls'])
    timing=assess_timing(json.loads((root/'timing.json').read_text()),require_preflight=True)
    verify_audit_results(report,physical,timing,causal)
    require_recovery_evidence(dict(report,physical=physical,timing=timing,validation=causal))
    if (sum(mask)!=report['teacher_positive_labels'] or report['model_requests']!=first
            or report['teacher_requests']!=len(rows)-first):raise ValueError('Recovery origin/label counts differ')
    proof=dict(passed=True,recovery_bc_candidate=True,full_task_bc_candidate=False,model_performance_verified=False,
               causal=causal,physical=physical,timing=timing,teacher_positive_labels=sum(mask),model_prefix_requests=first,
               source_root=str(root),completion_seal_sha256=sha(seal_path),source_hashes={name:sha(root/name) for name in ('result.json','binding.json','handoff.json','controllers.jsonl','physical_trace.json.gz','timing.json','decisions/manifest.json')})
    return rows,issued,mask,proof


def export_recovery(base_manifest,run_dirs,output,source):
    roots=[Path(run).resolve() for run in run_dirs]
    if len({r.name for r in roots})!=len(roots):raise ValueError('Duplicate recovery episode')
    checked=[(Path(run).resolve(),validate_recovery_run(run,source)) for run in run_dirs]
    base=json.loads(Path(base_manifest).read_text())
    if base.get('schema')!='panda_dp_events_v1':raise ValueError('Unexpected base dataset schema')
    episodes=copy.deepcopy(base['episodes']);ids={e['id'] for e in episodes}
    if len(ids)!=len(episodes) or any(root.name in ids for root,_ in checked):raise ValueError('Duplicate training episode')
    for episode in episodes:
        for row in episode['records']:
            if sha(row['observation_file'])!=row['observation_sha256']:raise ValueError('Base observation changed')
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    for root,(rows,issued,mask,proof) in checked:
        destination=output/root.name;destination.mkdir()
        episode=dict(id=root.name,split='train',source_manifest_sha256=sha(root/'decisions/manifest.json'),validation=proof,records=[])
        for i,(row,request,positive) in enumerate(zip(rows,issued,mask)):
            with np.load(root/'decisions'/row['observation_file'],allow_pickle=False) as f:arrays={k:f[k].copy() for k in f.files}
            episode['records'].append(recovery_record(row,request,arrays,positive,destination/f'decision-{i:06d}.npz'))
        episodes.append(episode)
    result=dict(schema='panda_dp_events_v1',scope='development teacher demonstrations plus explicitly masked mixed-origin recoveries',
                base_manifest_sha256=sha(base_manifest),exporter_sha256=sha(__file__),episodes=episodes)
    with (output/'manifest.json').open('x') as f:json.dump(result,f,allow_nan=False)
    return output/'manifest.json'


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--base-manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('runs',nargs='+',type=Path);args=parser.parse_args()
    sys.path[:0]=[str(args.source),str(args.source/'tests')]
    print(export_recovery(args.base_manifest,args.runs,args.output,args.source))
