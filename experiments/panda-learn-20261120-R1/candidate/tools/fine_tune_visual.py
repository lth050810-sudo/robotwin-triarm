"""Development fine-tuning with the visual encoder enabled; no runtime fallback."""
import argparse,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
import fine_tune_cached
from fine_tune_cached import select_training_dataset,check_normalization_scope,sampling_weights


def encoder_probe_parameter(model):
    # The upstream encoder has an empty dtype/device placeholder Parameter.
    return next(p for p in model.encoder.parameters() if p.requires_grad and p.numel())


def main():
    from policy.robofactory_dp_panda.train import load_checkpoint,save_checkpoint,cache_observations,make_batch
    from policy.robofactory_dp_panda import policy as policy_module
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=5000);p.add_argument('--lr',type=float,default=1e-5);args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    model,parent=load_checkpoint(args.checkpoint,'cuda:0')
    dataset=select_training_dataset(args.manifest,'all');selected=check_normalization_scope(parent,dataset,False)
    if not all(p.requires_grad for p in model.parameters()):raise ValueError('All encoder and policy parameters must train')
    cache=cache_observations(dataset,include_time=model.config.get('include_time',False),rotation_representation=model.config.get('rotation_representation','quaternion'))
    weights=sampling_weights(dataset,'uniform')
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-6)
    meta=dict(parent=parent,arguments=vars(args),normalization_episodes=selected,scope='four-development-episode end-to-end visual fine-tuning',batch_size=4,encoder_frozen=False,sampling='uniform',initial_checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),trainer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),training_helpers_sha256=hashlib.sha256(Path(fine_tune_cached.__file__).read_bytes()).hexdigest(),policy_source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(policy_module.__file__).parent.glob('*.py')})
    (out/'run.json').write_text(json.dumps(meta,indent=2))
    probe=encoder_probe_parameter(model);before=probe.detach().clone();start=time.monotonic();draws=np.zeros(len(dataset),dtype=int)
    for step in range(1,args.steps+1):
        ids=np.random.choice(len(dataset),4,p=weights);np.add.at(draws,ids,1)
        batch=make_batch(dataset,cache,ids,'cuda:0')
        model.train();optimizer.zero_grad(set_to_none=True);losses=model.compute_loss(batch)
        if not torch.isfinite(losses['total']):raise ValueError('Nonfinite loss')
        losses['total'].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if step==1 and not any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.encoder.parameters()):raise ValueError('Missing encoder gradient')
        optimizer.step()
        if step==1 or step%250==0:
            row=dict(step=step,elapsed=time.monotonic()-start,**{k:float(v.detach()) for k,v in losses.items()},encoder_probe_max_change=float((probe.detach()-before).abs().max()))
            with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
        if step%1000==0 or step==args.steps:
            meta['step']=step;save_checkpoint(out/f'model-{step}.pt',model,meta)
    np.save(out/'sampling-counts.npy',draws)


if __name__=='__main__':main()
