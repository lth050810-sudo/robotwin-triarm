"""Paired, read-only discrete audit on identical saved public histories."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); j = a.job
    sys.path[:0] = [str(j/'src'), str(j/'upstream')]
    from policy.robofactory_dp_panda.train import load_checkpoint
    from policy.robofactory_dp_panda.observation import encode_observation, CAMERAS
    torch.set_num_threads(4)
    paths = {name:j/directory/'model-10000.pt' for name,directory in [
        ('visual','train-recovery-v1'),('state','train-recovery-state-matched-v1')]}
    models = {name:load_checkpoint(path,'cuda:0')[0] for name,path in paths.items()}
    v, s = models['visual'], models['state']
    assert v.config == s.config
    for k,value in v.encoder.state_dict().items():
        assert torch.equal(value,s.encoder.state_dict()[k]), k
    for key in ('low_center','low_scale','action_center','action_scale'):
        assert torch.equal(getattr(v,key),getattr(s,key)), key
    low_dim = s.low_center.numel()
    assert torch.count_nonzero(s.context[0].weight.reshape(256,3,-1)[:,:,:-low_dim]) == 0
    manifest = j/'data-recovery-v1/manifest.json'
    episodes = json.loads(manifest.read_text())['episodes']
    rollout = j/'model-recovery-v1-seed0-sample42'
    count = json.loads((rollout/'result.json').read_text())['manifest']['decisions']
    records = []
    for i in range(count):
        path = rollout/'decisions'/f'decision-{i:06d}.npz'
        meta = json.loads((path.parent/f'decision-{i:06d}-request.json').read_text())['observation']
        records.append(dict(observation=meta,observation_file=str(path),observation_sha256=sha(path),positive_label=False))
    cases = [dict(id='saved_model_rollout',records=records),*episodes]
    results = []; sources = []
    with torch.no_grad():
        for case in cases:
            rows = case['records']; embeddings = []
            for start in range(0,len(rows),8):
                encoded = []
                for row in rows[start:start+8]:
                    path = Path(row['observation_file']); digest = sha(path)
                    assert digest == row['observation_sha256']
                    sources.append(dict(path=str(path),sha256=digest))
                    with np.load(path,allow_pickle=False) as f:
                        raw = dict(row['observation'],images={k:f[k] for k in CAMERAS},state=f['state'],control_target=f['control_target'],ee=f['ee'])
                        encoded.append(encode_observation(raw,include_time=True,rotation_representation=v.config.get('rotation_representation','quaternion')))
                obs = {k:torch.as_tensor(np.stack([x[k] for x in encoded]),device='cuda:0') for k in encoded[0]}
                obs['low'] = (obs['low']-v.low_center)/v.low_scale
                embeddings.extend(v.encoder(obs).unbind(0))
            histories = torch.stack([torch.cat([embeddings[max(0,i-2)],embeddings[max(0,i-1)],embeddings[i]]) for i in range(len(rows))])
            for name,model in models.items():
                heads = model.heads(model.context(histories)); decisions = []
                for i,row in enumerate(rows):
                    kind = int(heads[0][i,2].argmax())
                    members = model.decode_members(heads[1][i,2],kind).cpu().tolist()
                    states = row['observation']['contact']['states']
                    held = [states[f'arm_{k}']=='HELD' for k in range(3)]
                    item = dict(event=i,sim_step=row['observation']['sim_step'],kind=kind,members=members,
                        public_held=held,move_holding_consistent=members==held if kind<2 else None,
                        copy_pose=(heads[4][i,2]>0).cpu().tolist())
                    if case['id']=='saved_model_rollout' and name=='visual':
                        saved = json.loads((rollout/f'prediction-{i:06d}.json').read_text())['prediction']
                        assert (kind,members,item['copy_pose']) == (saved['kind'],saved['members'],saved['copy_pose'])
                    if row['positive_label']:
                        truth = row['label']
                        item.update(true_kind=truth['kind'],kind_correct=kind==truth['kind'],members_correct=members==truth['members'],
                            copy_pose_correct=item['copy_pose']==truth['copy_pose'] if truth['kind']<2 else None)
                    decisions.append(item)
                positives = [r for r in decisions if 'true_kind' in r]
                by_kind = {str(k):dict(total=sum(r['true_kind']==k for r in positives),correct=sum(r['true_kind']==k and r['kind_correct'] for r in positives)) for k in range(8)}
                results.append(dict(case=case['id'],model=name,total=len(rows),positive=len(positives),
                    kind_correct=sum(r['kind_correct'] for r in positives),members_correct=sum(r['members_correct'] for r in positives),
                    move_state_conflicts=sum(r['move_holding_consistent'] is False for r in decisions),by_true_kind=by_kind,rows=decisions))
    report = dict(scope='Identical saved histories; offline diagnostic only. No teacher action is an oracle for a deviated rollout. State variant is not a visual policy.',
        checkpoints={n:dict(path=str(path),sha256=sha(path)) for n,path in paths.items()},manifest_sha256=sha(manifest),
        source_sha256=sha(__file__),encoder_and_normalizers_equal=True,state_visual_coefficients_zero=True,
        visual_saved_discrete_predictions_reproduced=True,sources=sources,results=results)
    with a.output.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps([{k:v for k,v in r.items() if k not in ('rows','by_true_kind')} for r in results],indent=2))


if __name__=='__main__':
    main()
