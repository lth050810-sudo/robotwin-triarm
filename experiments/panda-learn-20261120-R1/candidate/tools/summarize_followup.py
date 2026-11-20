"""Report all followup ablations and physical attempts without filtering failures."""
import argparse,json,hashlib
from pathlib import Path

def read(p):return json.loads(p.read_text())

def summarize(j):
    result=dict(scope='development seed0; no generalization or complete learned success implied',training=[],rollouts=[],offline=[])
    for name in ['followup-balanced-v1','followup-uniform-v1','followup-time100-v1','followup-limited-copy-v1','followup-limited-copy-v2','followup-state-only-v1','followup-joint-members-v1','followup-four-episode-v1','followup-four-episode-v2','followup-visual-v1','followup-visual-v2','followup-restored-copy-v1','followup-noop-weight-v1','followup-continuous-only-v1','followup-continuous-only-v2']:
        p=j/name;meta=read(p/'run.json');progress=p/'progress.jsonl'
        lines=progress.read_text().splitlines() if progress.exists() else [];last=json.loads(lines[-1]) if lines else None
        checkpoint=p/f"model-{last['step']}.pt" if last else None
        complete=bool(checkpoint and checkpoint.exists() and last['step']==meta['arguments']['steps'])
        result['training'].append(dict(name=name,status='completed' if complete else 'failed_logging_probe' if name=='followup-visual-v1' else 'partial',arguments=meta['arguments'],last_record=last,batch_size=meta.get('batch_size',8),encoder_frozen=meta.get('encoder_frozen',True),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint and checkpoint.exists() else None))
    for name in ['model-followup-limited-copy-v1-sample42','model-followup-limited-copy-v2-sample42','model-followup-observed-holding-sample42','model-followup-state-only-sample42','model-followup-joint-members-v1-sample42','model-followup-four-episode-v1-sample42','model-followup-four-episode-v2-sample42','model-followup-visual-v2-sample42','model-followup-noop-weight-v1-sample42','model-followup-continuous-only-v2-sample42']:
        p=j/name;row=dict(name=name,status='pending',result_path=str(p/'result.json'))
        if (p/'result.json').exists():
            r=read(p/'result.json');lines=[json.loads(s) for s in (p/'progress.jsonl').read_text().splitlines()]
            reasons=[]
            for v in lines:
                if not v['accepted']:
                    reason=v['feedback'].get('reason');reasons.append(reason if isinstance(reason,str) else reason.get('reason') if isinstance(reason,dict) else reason)
            row.update(status='passed' if r['passed'] else 'failed',error=r['error'],actual_requests=r['manifest']['decisions'],accepted=sum(v['accepted'] for v in lines),rejected=sum(not v['accepted'] for v in lines),rejection_reasons=reasons,raw_predictions=len(list(p.glob('prediction-*.json'))),last_sim_step=lines[-1]['sim_step'],terminal=r['terminal'],timing=r['timing'],source_unchanged=r['source_unchanged'],observed_holding=r.get('observed_holding',False),learned_success=r['learned_success'],motion_quality=r['motion_quality'],state_only='state-only' in name)
            row['preflight_collision_rejections']=sum(not v['accepted'] and isinstance(v['feedback'].get('reason'),dict) and v['feedback']['reason'].get('stage')=='preflight' and v['feedback']['reason'].get('reason')=='COLLISION' for v in lines)
        result['rollouts'].append(row)
    for p in sorted([*j.glob('offline-followup-*.json'),*j.glob('evidence/followup-*-offline.json')]):
        r=read(p);result['offline'].append({k:r[k] for k in ['checkpoint','total','kind_correct','valid_requests','structural_match']})
    result['expert_equivalence']=read(j/'evidence/observed-holding-expert-equivalence.json')
    result['joint_members_provenance']=read(j/'evidence/joint-members-provenance.json')
    result['four_episode_normalization_audit']=read(j/'evidence/four-episode-normalization-audit.json')
    result['continuous_only_freeze_audit']=read(j/'evidence/continuous-only-freeze-audit.json')
    result['not_physically_evaluated']=[dict(name='followup-restored-copy-v1',reason='first movement still predicted hold in fixed development observation; continued training sampling study'),dict(name='followup-continuous-only-v1',reason='intermediate precision result inconsistent; lowered learning rate before physical evaluation')]
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=summarize(a.job)
    with a.output.open('x') as f:json.dump(r,f,indent=2)
    print(json.dumps([dict(name=v['name'],status=v['status'],requests=v.get('actual_requests'),accepted=v.get('accepted')) for v in r['rollouts']],indent=2))
