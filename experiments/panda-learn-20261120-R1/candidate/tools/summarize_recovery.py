"""Summarize this recovery phase without omitting unsuccessful experiments."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(j):
    result = dict(scope='Development only; one recovered failure, four layouts; no held-out evaluation',training=[],model_evaluations=[])
    for name in ('train-recovery-v1','train-recovery-state-v1','train-recovery-state-matched-v1'):
        root = j/name; meta = read(root/'run.json')
        last = json.loads((root/'progress.jsonl').read_text().splitlines()[-1])
        checkpoint = root/'model-10000.pt'
        assert last['step'] == meta['arguments']['steps'] == 10000 and checkpoint.is_file()
        result['training'].append(dict(name=name,arguments=meta['arguments'],last_record=last,
            checkpoint_sha256=sha(checkpoint),physically_evaluated=name!='train-recovery-state-v1',
            note='pilot superseded before physical evaluation to remove parent/extra-training confound' if name=='train-recovery-state-v1' else 'final10000 predeclared'))
    for name in ('model-state-consistency-v1-sample42','model-recovery-v1-seed0-sample42','model-recovery-state-matched-v1-seed0-sample42'):
        root = j/name; r = read(root/'result.json')
        rows = [json.loads(line) for line in (root/'progress.jsonl').read_text().splitlines()]
        reasons = [x['feedback']['reason'] for x in rows if not x['accepted']]
        result['model_evaluations'].append(dict(name=name,passed=r['passed'],learned_success=r['learned_success'],
            actual_requests=len(rows),accepted=sum(x['accepted'] for x in rows),refused=len(reasons),
            raw_predictions=len(list(root.glob('prediction-*.json'))),rejection_reasons=reasons,
            preflight_collision_refusals=sum(isinstance(x,dict) and x.get('stage')=='preflight' and x.get('reason')=='COLLISION' for x in reasons),
            error=r['error'],terminal=r['terminal'],timing=r['timing'],source_unchanged=r['source_unchanged'],
            observed_holding=r.get('observed_holding',False),state_only='state-matched' in name,
            motion_quality=r['motion_quality'],result_sha256=sha(root/'result.json')))
    recovery = j/'recovery-v1-seed0-sample42'; r = read(recovery/'result.json')
    ledger = [json.loads(line) for line in (recovery/'controllers.jsonl').read_text().splitlines()]
    result['teacher_recovery'] = dict(source=str(recovery),report=r,model_requests=sum(x['origin']=='model' for x in ledger),
        teacher_requests=sum(x['origin']=='teacher' for x in ledger),completion_seal=read(j/'evidence/recovery-v1-seed0-sample42-completion-seal.json'))
    manifest = j/'data-recovery-v1/manifest.json'; episodes = read(manifest)['episodes']
    result['dataset'] = dict(manifest=str(manifest),manifest_sha256=sha(manifest),
        episodes=[dict(id=e['id'],records=len(e['records']),positive=sum(x['positive_label'] for x in e['records'])) for e in episodes],
        total_records=sum(len(e['records']) for e in episodes),positive=sum(x['positive_label'] for e in episodes for x in e['records']),
        audit=read(j/'evidence/recovery-v1-data-audit.json'),full_teacher_episodes=4,mixed_origin_recovery_episodes=1,distinct_development_layouts=4)
    result['paired_state_audit'] = read(j/'evidence/recovery-state-matched-v1-discrete-audit.json')
    result['paired_state_selection'] = read(j/'evidence/recovery-state-matched-v1-selection.json')
    result['visual_input_shift'] = read(j/'evidence/model-recovery-v1-input-shift.json')
    result['offline_visual'] = [{k:v for k,v in read(p).items() if k not in ('metadata','rows')} for p in sorted((j/'evidence').glob('train-recovery-v1-*-offline.json'))]
    result['scope_limits'] = ['Teacher recovery is not learned success','Recovery contains93 labels from one failure, not93 independent cases',
        'State-only diagnostic is not a visual baseline','Accepted model prefixes are excluded from action supervision',
        'Prefix observations remain in causal history and train low-state normalization','No held-out/generalization success claim']
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=summarize(a.job)
    with a.output.open('x') as f:json.dump(r,f,indent=2)
    print(json.dumps([dict(name=x['name'],passed=x['passed'],requests=x['actual_requests'],accepted=x['accepted']) for x in r['model_evaluations']],indent=2))
