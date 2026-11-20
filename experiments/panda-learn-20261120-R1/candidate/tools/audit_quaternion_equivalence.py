"""Read-only physical-equivalence test: q and -q encode the same rotation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();j=a.job
    sys.path[:0]=[str(j/'src'),str(j/'upstream')]
    from policy.robofactory_dp_panda.train import load_checkpoint
    from policy.robofactory_dp_panda.observation import encode_observation,CAMERAS
    torch.set_num_threads(4)
    paths={n:j/d/'model-10000.pt' for n,d in [('visual','train-recovery-v1'),('state','train-recovery-state-matched-v1')]}
    models={n:load_checkpoint(path,'cuda:0')[0] for n,path in paths.items()}
    if any(m.config.get('rotation_representation','quaternion')!='quaternion' for m in models.values()):
        raise ValueError('Historical raw-quaternion feature probe only; use audit_rotation6d_inputs.py for matrix6d equivalence')
    cases=[];manifest=json.loads((j/'data-recovery-v1/manifest.json').read_text())
    for e in manifest['episodes']:
        indices=[i for i,r in enumerate(e['records']) if r['positive_label'] and r['label']['kind'] in (2,4,6)]
        if e['id']=='teacher-v3-0':indices=sorted(set(indices)|set(range(10,24)))
        for index in indices:cases.append((e['id'],index,e['records']))
    r=j/'model-recovery-v1-seed0-sample42';records=[]
    for i in range(20):
        path=r/'decisions'/f'decision-{i:06d}.npz'
        records.append(dict(observation_file=str(path),observation=json.loads((path.parent/f'decision-{i:06d}-request.json').read_text())['observation']))
    for i in (12,13,14,15,16,17,18,19):cases.append(('visual_rollout',i,records))
    results=[];sources={};cache={}
    def encoded(row):
        path=Path(row['observation_file'])
        if str(path) not in cache:
            sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path,allow_pickle=False) as f:
                cache[str(path)]=encode_observation(dict(row['observation'],images={k:f[k] for k in CAMERAS},state=f['state'],control_target=f['control_target'],ee=f['ee']),include_time=True)
        return cache[str(path)]
    def decision(model,embedding):
        h=model.heads(model.context(embedding));kind=int(h[0][0,2].argmax())
        return dict(kind=kind,members=model.decode_members(h[1][0,2],kind).cpu().tolist(),copy_pose=(h[4][0,2]>0).cpu().tolist(),support=(h[2][0,2]>0).cpu().tolist(),duration=int(h[3][0,2].argmax())+1)
    with torch.no_grad():
        for episode,index,rows in cases:
            es=[encoded(rows[max(0,i)]) for i in range(index-2,index+1)]
            obs={k:torch.as_tensor(np.stack([v[k] for v in es]),device='cuda:0') for k in es[0]}
            for name,m in models.items():
                raw=obs['low']; normalized=dict(obs,low=(raw-m.low_center)/m.low_scale)
                emb=m.encoder(normalized);baseline=decision(m,emb.reshape(1,-1));variants=[]
                for arm in range(3):
                    for history in ('all','latest'):
                        changed=raw.clone();time=slice(None) if history=='all' else slice(2,3)
                        q=slice(48+7*arm+3,48+7*arm+7);changed[time,q].mul_(-1)
                        alt=emb.clone();alt[:,-raw.shape[-1]:]=(changed-m.low_center)/m.low_scale
                        if index==cases[0][1] and episode==cases[0][0] and arm==0 and history=='all':
                            torch.testing.assert_close(alt,m.encoder(dict(obs,low=(changed-m.low_center)/m.low_scale)),atol=0,rtol=0)
                        prediction=decision(m,alt.reshape(1,-1))
                        fields=[k for k in ('kind','members','copy_pose','support') if prediction[k]!=baseline[k]]
                        # Duration only has meaning for contact requests, not moves.
                        if baseline['kind']>=2 and prediction['duration']!=baseline['duration']:fields.append('duration')
                        variants.append(dict(arm=arm,history=history,changed_fields=fields,prediction=prediction))
                results.append(dict(episode=episode,event=index,model=name,baseline=baseline,variants=variants))
    summary={name:dict(histories=sum(r['model']==name for r in results),variants=sum(6 for r in results if r['model']==name),
        changed=sum(bool(v['changed_fields']) for r in results if r['model']==name for v in r['variants']),
        kind_changed=sum('kind' in v['changed_fields'] for r in results if r['model']==name for v in r['variants'])) for name in models}
    report=dict(scope='Equivalent quaternion sign substitutions only, offline model inputs; no physical execution, labels or artifacts modified',
        checkpoints={n:dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for n,path in paths.items()},source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),sources=sources,summary=summary,results=results)
    with a.output.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
