"""Summarize every named development attempt, including failures and pending runs."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def read(path):return json.loads(path.read_text())

def summarize(job):
    manifest=read(job/'data-v2/manifest.json')
    report=dict(scope='development only; no held-out/generalization claim',episodes=[],attempts=[],offline=[],training=[])
    for e in manifest['episodes']:
        report['episodes'].append(dict(id=e['id'],requests=len(e['records']),positive=sum(r['positive_label'] for r in e['records']),source_validation_passed=e['validation'].get('passed')))
    for name in ['replay-v1','replay-v2','teacher-codec-v1','model-v4-seed0-sample42',*[f'model-v6-seed0-sample{s}' for s in (42,43,44)]]:
        path=job/name/'result.json'
        row=dict(name=name,status='pending',result_path=str(path))
        if path.exists():
            result=read(path);row.update(status='passed' if result.get('passed') else 'failed',error=result.get('error'),timing=result.get('timing'),source_unchanged=result.get('source_unchanged'),requests=result.get('requests',result.get('manifest',{}).get('decisions')),terminal=result.get('terminal'),learned_success=result.get('learned_success',False),motion_quality=result.get('motion_quality'))
            if 'physical' in result:row['teacher_physical']=result['physical']
            progress=job/name/'progress.jsonl'
            if progress.exists():
                lines=[json.loads(v) for v in progress.read_text().splitlines()]
                row['accepted_requests']=sum(r['accepted'] for r in lines)
                row['rejected_requests']=sum(not r['accepted'] for r in lines)
                if lines:row['last_sim_step']=lines[-1]['sim_step']
                times=[r['inference_s'] for r in lines if 'inference_s' in r]
                if times:row['inference_seconds']=dict(median=float(np.median(times)),max=max(times))
        report['attempts'].append(row)
    for path in sorted(job.glob('offline-v*.json')):
        result=read(path);row={k:result[k] for k in ('checkpoint','total','kind_correct','valid_requests','structural_match')}
        row['source']=str(path)
        for kind,key in [(0,'qpos_rad'),(1,'ee_mixed_xyz_quaternion')]:
            values=[r['arm_target_max_abs_error'] for r in result['rows'] if r['true_kind']==kind and 'arm_target_max_abs_error' in r]
            if values:row[key]=dict(samples=len(values),median_request_max_error=float(np.median(values)),max_error=max(values))
        report['offline'].append(row)
    for path in sorted(job.glob('train-single-v*')):
        run=read(path/'run.json');lines=(path/'loss.jsonl').read_text().splitlines()
        report['training'].append(dict(name=path.name,arguments=run['arguments'],last_record=json.loads(lines[-1]),normalization_episodes=run['normalization_episodes']))
    report['remaining_acceptance']=['No learned complete physical success unless an actual model attempt passes; core runtime pass alone excludes independent motion acceptance','Four-layout joint training and 12 development rollouts not run','No held-out evaluation']
    report['source_comparison']=read(job/'evidence/original-source-comparison-final.json')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    result=summarize(args.job)
    with args.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(attempts=[dict(name=r['name'],status=r['status'],requests=r.get('requests')) for r in result['attempts']]),indent=2))
