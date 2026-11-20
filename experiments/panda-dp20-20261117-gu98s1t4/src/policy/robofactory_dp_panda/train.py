"""Small development-only diffusion training run, with explicit provenance."""
import argparse,copy,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from .dataset import DecisionDataset,fit_train_normalizer
from .observation import encode_observation,CAMERAS
from .policy import PandaRequestPolicy

def save_checkpoint(path,model,metadata):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    torch.save(dict(schema_version=3,config=model.config,state=model.state_dict(),metadata=metadata,torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate()),path)

def load_checkpoint(path,device):
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    if checkpoint.get('schema_version')!=3:raise ValueError('Checkpoint predates aligned conditioning/reuse fields; retraining required')
    model=PandaRequestPolicy(**checkpoint['config']);model.load_state_dict(checkpoint['state'])
    return model.to(device).eval(),checkpoint['metadata']

def cache_observations(dataset,include_time=False,rotation_representation='quaternion'):
    cached={}
    for episode in dataset.episodes:
        for row in episode['records']:
            path=row['observation_file'];raw=Path(path).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=row['observation_sha256']:raise ValueError('Changed exported observation')
            with np.load(path,allow_pickle=False) as f:
                obs=dict(row['observation'],images={k:f[k] for k in CAMERAS},state=f['state'],control_target=f['control_target'],ee=f['ee'])
                cached[path]=encode_observation(obs,include_time=include_time,rotation_representation=rotation_representation)
    return cached

def make_batch(dataset,cache,indices,device):
    obs={k:[] for k in (*CAMERAS,'low')};values={k:[] for k in ('continuous','continuous_valid','valid','kind','members','support','duration','copy_pose','copy_grip')}
    for index in indices:
        episode,current=dataset.index[int(index)];records=episode['records']
        positions=np.arange(current-2,current+6);ids=np.clip(positions,0,len(records)-1)
        rows=[records[int(i)] for i in ids]
        for k in obs:obs[k].append(np.stack([cache[r['observation_file']][k] for r in rows[:3]]))
        valid=np.array([0<=p<len(records) and r['positive_label'] for p,r in zip(positions,rows)])
        values['valid'].append(valid)
        for k in values:
            if k!='valid':values[k].append(np.asarray([r['label'][k] for r in rows]))
    result={k:torch.as_tensor(np.stack(v),device=device) for k,v in values.items()}
    result['obs']={k:torch.as_tensor(np.stack(v),device=device) for k,v in obs.items()}
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--episode',default='teacher-v3-0');p.add_argument('--steps',type=int,default=1000);p.add_argument('--device',default='cuda:0');p.add_argument('--prediction-type',choices=['epsilon','sample'],default='epsilon');p.add_argument('--include-time',action='store_true');p.add_argument('--rotation-representation',choices=['quaternion','matrix6d'],default='quaternion');args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(42);np.random.seed(42);random.seed(42);torch.set_num_threads(4)
    dataset=DecisionDataset(args.manifest,'train')
    dataset.episodes=[e for e in dataset.episodes if args.episode=='all' or e['id']==args.episode]
    dataset.index=[(e,i) for e in dataset.episodes for i in range(len(e['records']))]
    if not dataset.index:raise ValueError('No selected training episode')
    cache=cache_observations(dataset,include_time=args.include_time,rotation_representation=args.rotation_representation);normalizer=fit_train_normalizer(dataset)
    model=PandaRequestPolicy(prediction_type=args.prediction_type,include_time=args.include_time,rotation_representation=args.rotation_representation).to(args.device)
    for key in ('action_center','action_scale'):getattr(model,key).copy_(torch.as_tensor(normalizer[key],device=args.device))
    low=np.stack([v['low'] for v in cache.values()]);lo=low.min(0);hi=low.max(0)
    model.low_center.copy_(torch.as_tensor((lo+hi)/2,device=args.device));model.low_scale.copy_(torch.as_tensor(np.where(hi-lo>1e-8,(hi-lo)/2,1.),device=args.device))
    ema=copy.deepcopy(model).eval();optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-6)
    kinds=[e['records'][i]['label']['kind'] for e,i in dataset.index if e['records'][i]['positive_label']]
    counts=np.bincount(kinds,minlength=8)
    weights=np.array([1/max(1,counts[e['records'][i]['label']['kind']]) if e['records'][i]['positive_label'] else 0 for e,i in dataset.index]);weights/=weights.sum()
    source_files=list(Path(__file__).parent.glob('*.py'))
    metadata=dict(arguments=vars(args),manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},torch_version=torch.__version__,upstream='37426a4c67cd307dbff8009c95080975105e0b51',scope='development overfit',normalization_episodes=[e['id'] for e in dataset.episodes],class_counts=counts.tolist(),started=time.time())
    (out/'run.json').write_text(json.dumps(metadata,indent=2))
    start=time.monotonic()
    for step in range(1,args.steps+1):
        batch=make_batch(dataset,cache,np.random.choice(len(dataset),4,p=weights),args.device)
        model.train();optimizer.zero_grad(set_to_none=True);losses=model.compute_loss(batch)
        if not torch.isfinite(losses['total']):raise ValueError('Nonfinite training loss')
        losses['total'].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        decay=min(.999,1-(1+step)**(-.75))
        with torch.no_grad():
            for a,b in zip(ema.parameters(),model.parameters()):a.lerp_(b,1-decay)
        if step==1 or step%25==0:
            row=dict(step=step,elapsed=time.monotonic()-start,**{k:float(v.detach()) for k,v in losses.items()})
            with (out/'loss.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
        if step==1 or step%max(250,args.steps//4)==0 or step==args.steps:
            metadata['step']=step
            save_checkpoint(out/f'ema-{step}.pt',ema,metadata)
            save_checkpoint(out/f'model-{step}.pt',model,metadata)
            torch.save(optimizer.state_dict(),out/f'optimizer-{step}.pt')

if __name__=='__main__':main()
