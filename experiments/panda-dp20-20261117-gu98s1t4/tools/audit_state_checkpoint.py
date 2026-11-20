"""State-only checkpoint audit; each checkpoint uses its own public projection."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--upstream',required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--rollout',type=Path,action='append',default=[]);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    sys.path[:0]=[a.source,a.upstream]
    from policy.robofactory_dp_panda.train import load_checkpoint
    from policy.robofactory_dp_panda.observation import encode_observation,CAMERAS
    torch.set_num_threads(4);m,metadata=load_checkpoint(a.checkpoint,'cuda:0');lowdim=m.low_center.numel();width=m.context[0].in_features//3
    assert torch.count_nonzero(m.context[0].weight.reshape(256,3,width)[:,:,:-lowdim])==0,'Only exact state-only models allowed'
    cases=json.loads(a.manifest.read_text())['episodes'];source_hashes={};mode=m.config.get('rotation_representation','quaternion')
    for root in a.rollout:
        count=json.loads((root/'result.json').read_text())['manifest']['decisions'];records=[]
        for i in range(count):
            path=root/'decisions'/f'decision-{i:06d}.npz';meta=json.loads((path.parent/f'decision-{i:06d}-request.json').read_text())['observation']
            records.append(dict(observation=meta,observation_file=str(path),positive_label=False))
        cases.append(dict(id=root.name,records=records))
    reports=[]
    with torch.no_grad():
        for case in cases:
            values=[];first=[]
            for i,row in enumerate(case['records']):
                path=Path(row['observation_file']);digest=hashlib.sha256(path.read_bytes()).hexdigest();source_hashes[str(path)]=digest
                if 'observation_sha256' in row:assert digest==row['observation_sha256']
                with np.load(path,allow_pickle=False) as f:
                    raw=dict(row['observation'],images={k:f[k] for k in CAMERAS},state=f['state'],control_target=f['control_target'],ee=f['ee'])
                    encoded=encode_observation(raw,include_time=m.config['include_time'],rotation_representation=mode)
                values.append(encoded['low'])
                if i<3:first.append(encoded)
            histories=torch.as_tensor(np.stack([[values[max(0,i-2)],values[max(0,i-1)],values[i]] for i in range(len(values))]),device='cuda:0')
            embeddings=torch.zeros(len(values),3,width,device='cuda:0');embeddings[:,:,-lowdim:]=(histories-m.low_center)/m.low_scale
            # Match the deployed batch size. GPU matmul kernels can change
            # rounding with batch size even when zero RGB coefficients agree.
            context=torch.cat([m.context(row.flatten().unsqueeze(0)) for row in embeddings])
            # Exact-zero RGB coefficients permit this audit shortcut. Compare
            # with ordinary full-camera feature computation on a real history.
            obs={k:torch.as_tensor(np.stack([x[k] for x in first]),device='cuda:0').unsqueeze(0) for k in first[0]}
            torch.testing.assert_close(context[2:3],m.features(obs),atol=1e-5,rtol=1e-5)
            separate=[m.heads(row.unsqueeze(0)) for row in context]
            heads=tuple(torch.cat([h[k] for h in separate]) for k in range(6));rows=[]
            for i,row in enumerate(case['records']):
                kind=int(heads[0][i,2].argmax());members=m.decode_members(heads[1][i,2],kind).cpu().tolist();states=row['observation']['contact']['states']
                held=[states[f'arm_{k}']=='HELD' for k in range(3)]
                item=dict(event=i,sim_step=row['observation']['sim_step'],kind=kind,members=members,copy_pose=(heads[4][i,2]>0).cpu().tolist(),move_state_conflict=kind<2 and members!=held)
                if row['positive_label']:
                    label=row['label'];item.update(true_kind=label['kind'],kind_correct=kind==label['kind'],members_correct=members==label['members'])
                rows.append(item)
            positive=[r for r in rows if 'true_kind' in r]
            by_kind={str(k):dict(total=sum(r['true_kind']==k for r in positive),correct=sum(r['true_kind']==k and r['kind_correct'] for r in positive)) for k in range(8)}
            reports.append(dict(episode=case['id'],total=len(rows),positive=len(positive),kind_correct=sum(r['kind_correct'] for r in positive),members_correct=sum(r['members_correct'] for r in positive),move_state_conflicts=sum(r['move_state_conflict'] for r in rows),by_kind=by_kind,rows=rows))
    result=dict(scope='Offline discrete diagnostic only, no continuous-action or physical-success claim; failed-rollout histories have no teacher action truth',config=m.config,
        checkpoint=str(a.checkpoint),checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),state_only_coefficients_verified=True,full_camera_context_crosscheck_passed=True,
        normalization_episodes=metadata['normalization_episodes'],sources=source_hashes,reports=reports)
    with a.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps([{k:v for k,v in r.items() if k not in ('rows','by_kind')} for r in reports],indent=2))


if __name__=='__main__':main()
