"""Read-only paired-input sensitivity diagnostic, never used for action execution."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
import torch


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    j=args.job;sys.path[:0]=[str(j/'src'),str(j/'upstream')]
    from policy.robofactory_dp_panda.train import load_checkpoint
    from policy.robofactory_dp_panda.observation import encode_observation,CAMERAS
    torch.set_num_threads(4)
    checkpoint=j/'followup-joint-members-v1/model-10000.pt'
    model,_=load_checkpoint(checkpoint,'cuda:0')
    episode=next(e for e in json.loads((j/'data-limited-copy-v1.json').read_text())['episodes'] if e['id']=='teacher-v3-0')
    histories={};sources=[]
    for mode in ('teacher','rollout'):
        encoded=[]
        for index in (9,10,11):
            if mode=='teacher':
                row=episode['records'][index];metadata=row['observation'];path=Path(row['observation_file'])
            else:
                root=j/'model-followup-joint-members-v1-sample42/decisions'
                issued=root/f'decision-{index:06d}-request.json'
                metadata=json.loads(issued.read_text())['observation'];path=root/f'decision-{index:06d}.npz'
            with np.load(path,allow_pickle=False) as f:
                obs=dict(metadata,images={k:f[k] for k in CAMERAS},state=f['state'],control_target=f['control_target'],ee=f['ee'])
                encoded.append(encode_observation(obs,include_time=True,rotation_representation=model.config.get('rotation_representation','quaternion')))
            sources.append(dict(mode=mode,event=index,npz=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        histories[mode]={k:torch.tensor(np.stack([v[k] for v in encoded]),device='cuda:0').unsqueeze(0) for k in encoded[0]}
    variants={'teacher_full':histories['teacher'],'rollout_full':histories['rollout'],
        'rollout_with_teacher_rgb':dict(histories['teacher'],low=histories['rollout']['low']),
        'rollout_with_teacher_low':dict(histories['rollout'],low=histories['teacher']['low'])}
    reference=np.array(episode['records'][11]['label']['continuous'][:24]).reshape(3,8)[:,:7]
    rows=[]
    for name,obs in variants.items():
        predictions=[model.predict_request(obs,torch.Generator(device='cuda:0').manual_seed(seed)) for seed in range(8)]
        targets=np.array([r['continuous'][:24] for r in predictions]).reshape(8,3,8)[:,:,:7]
        rows.append(dict(variant=name,kinds=[r['kind'] for r in predictions],qpos_comparable=all(r['kind']==0 for r in predictions),max_sampling_std_rad=float(targets.std(0).max()),mean_target_distance_to_teacher_rad=float(np.abs(targets.mean(0)-reference).max()),per_arm_mean_target_distance_rad=np.abs(targets.mean(0)-reference).max(1).tolist()))
    result=dict(scope='offline input sensitivity only; mixed observations are diagnostic counterfactuals, not valid physical states or deployed policy inputs; reference is not an oracle for perturbed states',checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),sources=sources,rows=rows)
    with args.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
