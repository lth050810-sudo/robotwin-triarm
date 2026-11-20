"""Controlled development ablation; frozen visual encoder, unchanged public policy."""
import argparse,copy,hashlib,json,random,time,types
from pathlib import Path
import numpy as np
import torch

def sampling_weights(dataset,mode):
    rows=[e['records'][i] for e,i in dataset.index]
    if mode not in ('uniform','balanced','no_op_downweight'):raise ValueError(mode)
    counts=np.bincount([r['label']['kind'] for r in rows if r['positive_label']],minlength=8)
    weights=np.array([0. if not r['positive_label'] else (1./counts[r['label']['kind']] if mode=='balanced' else 1.) for r in rows])
    if mode=='no_op_downweight':
        for i,row in enumerate(rows):
            label=row['label']
            if label['kind']<2 and all(label.get('copy_pose',[False]*3)) and all(label.get('copy_grip',[False]*3)):
                weights[i]*=.1
    if not weights.sum():raise ValueError('No positive labels')
    return weights/weights.sum()

@torch.no_grad()
def encode_history(model,obs):
    b=obs['low'].shape[0]
    flattened={k:v.reshape(b*3,*v.shape[2:]) for k,v in obs.items()}
    flattened['low']=(flattened['low']-model.low_center)/model.low_scale
    return model.encoder(flattened).reshape(b,-1).detach()

def use_cached_encoder(model):
    for p in model.encoder.parameters():p.requires_grad_(False)
    model.features=types.MethodType(lambda self,obs:self.context(obs['embedding']),model)

def train_continuous_head_only(model):
    for parameter in model.parameters():parameter.requires_grad_(False)
    for parameter in model.unet.parameters():parameter.requires_grad_(True)

def set_time_gain(model,gain):
    if not np.isfinite(gain) or gain<=0:raise ValueError('Invalid time gain')
    if gain!=1 and not model.config.get('include_time'):raise ValueError('Public time input required')
    if model.config.get('include_time'):model.low_scale[-1].div_(gain)

def use_state_only_context(model):
    # Diagnostic ablation only. Zero visual coefficients persist in the saved
    # weights; ordinary inference therefore also ignores images.
    layer=model.context[0];width=layer.in_features//3;low=model.low_center.numel()
    mask=torch.ones_like(layer.weight)
    for t in range(3):mask[:,t*width:(t+1)*width-low]=0
    with torch.no_grad():layer.weight.mul_(mask)
    layer.weight.register_hook(lambda gradient:gradient*mask)

def convert_joint_members(model):
    from policy.robofactory_dp_panda.policy import PandaRequestPolicy
    if model.config.get('membership_mode','binary')=='categorical':return model
    new=PandaRequestPolicy(**dict(model.config,membership_mode='categorical')).to(next(model.parameters()).device).eval()
    state={k:v for k,v in model.state_dict().items() if not k.startswith('discrete.')}
    result=new.load_state_dict(state,strict=False)
    if set(result.missing_keys)!={'discrete.weight','discrete.bias'} or result.unexpected_keys:raise ValueError('Unexpected conversion state')
    with torch.no_grad():
        for name in ('weight','bias'):
            old=getattr(model.discrete,name).reshape(8,320,*getattr(model.discrete,name).shape[1:])
            dest=getattr(new.discrete,name).reshape(8,325,*getattr(new.discrete,name).shape[1:])
            dest[:,:8].copy_(old[:,:8]);dest[:,16:].copy_(old[:,11:])
            for mask in range(8):
                dest[:,8+mask].zero_()
                for i in range(3):
                    if mask&(1<<i):dest[:,8+mask].add_(old[:,8+i])
    return new

def select_training_dataset(manifest,episode):
    from policy.robofactory_dp_panda.dataset import DecisionDataset
    dataset=DecisionDataset(manifest,'train')
    dataset.episodes=[e for e in dataset.episodes if episode=='all' or e['id']==episode]
    dataset.index=[(e,i) for e in dataset.episodes for i in range(len(e['records']))]
    if not dataset.index:raise ValueError('No selected training episode')
    return dataset

def check_normalization_scope(parent,dataset,refit):
    selected=[e['id'] for e in dataset.episodes]
    if parent['normalization_episodes']!=selected and not refit:raise ValueError('Changed normalization scope requires explicit refit')
    return selected

def main():
    from policy.robofactory_dp_panda.train import load_checkpoint,save_checkpoint,cache_observations,make_batch
    from policy.robofactory_dp_panda.dataset import DecisionDataset,fit_train_normalizer
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--sampling',choices=['uniform','balanced','no_op_downweight'],required=True);p.add_argument('--steps',type=int,default=6000);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--time-gain',type=float,default=1.);p.add_argument('--refit-actions',action='store_true');p.add_argument('--refit-normalization',action='store_true');p.add_argument('--episode',default='teacher-v3-0');p.add_argument('--state-only',action='store_true');p.add_argument('--joint-members',action='store_true');p.add_argument('--continuous-only',action='store_true');p.add_argument('--rotation-6d',action='store_true');args=p.parse_args()
    if args.rotation_6d and not args.refit_normalization:raise ValueError('Rotation migration requires explicit normalization refit')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    model,parent=load_checkpoint(args.checkpoint,'cuda:0')
    if args.rotation_6d:
        from policy.robofactory_dp_panda.migration import convert_rotation6d
        model=convert_rotation6d(model)
    if args.joint_members:model=convert_joint_members(model)
    if args.state_only:use_state_only_context(model)
    d=select_training_dataset(args.manifest,args.episode)
    selected=check_normalization_scope(parent,d,args.refit_normalization)
    if args.refit_actions or args.refit_normalization:
        norm=fit_train_normalizer(d)
        for key in ('action_center','action_scale'):getattr(model,key).copy_(torch.as_tensor(norm[key],device='cuda:0'))
    raw=cache_observations(d,include_time=model.config.get('include_time',False),rotation_representation=model.config.get('rotation_representation','quaternion'));batches=[]
    if args.refit_normalization:
        low=np.stack([v['low'] for v in raw.values()]);lo=low.min(0);hi=low.max(0)
        model.low_center.copy_(torch.as_tensor((lo+hi)/2,device='cuda:0'))
        model.low_scale.copy_(torch.as_tensor(np.where(hi-lo>1e-8,(hi-lo)/2,1.),device='cuda:0'))
    set_time_gain(model,args.time_gain)
    for i in range(len(d)):
        b=make_batch(d,raw,[i],'cuda:0');b['obs']={'embedding':encode_history(model,b['obs'])};batches.append(b)
    del raw
    all_batch={k:torch.cat([b[k] for b in batches]) for k in batches[0] if k!='obs'}
    all_batch['obs']={'embedding':torch.cat([b['obs']['embedding'] for b in batches])}
    use_cached_encoder(model);weights=sampling_weights(d,args.sampling)
    if args.continuous_only:train_continuous_head_only(model)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr,weight_decay=1e-6)
    from policy.robofactory_dp_panda import policy as policy_module
    meta=dict(parent=parent,arguments=vars(args),manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),initial_checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),normalization_episodes=selected,scope='development-only frozen-encoder experiment',trainer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),policy_source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(policy_module.__file__).parent.glob('*.py')})
    (out/'run.json').write_text(json.dumps(meta,indent=2))
    positive=all_batch['valid'][:,2];moves=positive&(all_batch['kind'][:,2]<2)
    first=int(torch.where(moves&~all_batch['copy_pose'][:,2].all(-1))[0][0])
    start=time.monotonic();draws=np.zeros(len(d),dtype=int)
    for step in range(1,args.steps+1):
        ids=np.random.choice(len(d),8,p=weights);np.add.at(draws,ids,1)
        batch={k:v[ids] for k,v in all_batch.items() if k!='obs'};batch['obs']={'embedding':all_batch['obs']['embedding'][ids]}
        model.train();optimizer.zero_grad(set_to_none=True);losses=model.compute_loss(batch)
        if not torch.isfinite(losses['total']):raise ValueError('Nonfinite loss')
        losses['total'].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        if step==1 or step%250==0:
            model.eval()
            with torch.no_grad():
                heads=model.heads(model.features(all_batch['obs']))
                type_ok=heads[0][:,2].argmax(-1)==all_batch['kind'][:,2]
                pose_ok=((heads[4][:,2]>0)==all_batch['copy_pose'][:,2]).all(-1)
                grip_ok=((heads[5][:,2]>0)==all_batch['copy_grip'][:,2]).all(-1)
                member_predictions=torch.stack([model.decode_members(logits,int(kind.argmax())) for logits,kind in zip(heads[1][:,2],heads[0][:,2])])
                member_ok=(member_predictions==all_batch['members'][:,2]).all(-1)
                row=dict(step=step,elapsed=time.monotonic()-start,total_loss=float(losses['total']),kind_correct=int(type_ok[positive].sum()),members_correct=int(member_ok[positive].sum()),positive=int(positive.sum()),pose_copy_correct=int(pose_ok[moves].sum()),grip_copy_correct=int(grip_ok[moves].sum()),moves=int(moves.sum()),first_active_index=first,first_active_copy_probability=heads[4][first,2].sigmoid().cpu().tolist(),first_active_copy_correct=bool(pose_ok[first]),first_active_draws=int(draws[first]))
            with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
        if step%2000==0 or step==args.steps:
            meta['step']=step;save_checkpoint(out/f'model-{step}.pt',model,meta)
    np.save(out/'sampling-counts.npy',draws)

if __name__=='__main__':main()
