"""Read-only development diagnostics; never claims physical task success."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--upstream',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--episode',default='teacher-v3-0');args=p.parse_args()
    sys.path[:0]=[args.source,args.upstream]
    from policy.robofactory_dp_panda.train import load_checkpoint,cache_observations,make_batch
    from policy.robofactory_dp_panda.dataset import DecisionDataset
    from policy.robofactory_dp_panda.codec import decode_payload
    from policy.robofactory_dp_panda.observation import CAMERAS
    torch.set_num_threads(4)
    dataset=DecisionDataset(args.manifest,'train');dataset.episodes=[e for e in dataset.episodes if args.episode=='all' or e['id']==args.episode];dataset.index=[(e,i) for e in dataset.episodes for i in range(len(e['records']))]
    if not dataset.index:raise ValueError('No selected training episode')
    model,metadata=load_checkpoint(args.checkpoint,'cuda:0');cache=cache_observations(dataset,include_time=model.config.get('include_time',False),rotation_representation=model.config.get('rotation_representation','quaternion'));generator=torch.Generator(device='cuda:0').manual_seed(42)
    rows=[];start=time.monotonic()
    for index,(episode,i) in enumerate(dataset.index):
        row=episode['records'][i]
        if not row['positive_label']:continue
        prediction=model.predict_request(make_batch(dataset,cache,[index],'cuda:0')['obs'],generator)
        result=dict(episode=episode['id'],event=i,kind_correct=prediction['kind']==row['label']['kind'],predicted_kind=prediction['kind'],true_kind=row['label']['kind'])
        if row['label']['kind']<2:
            result['copy_pose_correct']=bool(np.array_equal(prediction['copy_pose'],row['label']['copy_pose']))
            result['copy_grip_correct']=bool(np.array_equal(prediction['copy_grip'],row['label']['copy_grip']))
            result['predicted_copy_pose']=np.asarray(prediction['copy_pose'],dtype=bool).tolist()
            result['true_copy_pose']=row['label']['copy_pose']
        with np.load(row['observation_file']) as f:obs=dict(row['observation'],state=f['state'],control_target=f['control_target'],ee=f['ee'])
        try:
            decoded=decode_payload(prediction,obs);expected=decode_payload(row['label'],obs);result['valid_request']=True
            result['structural_match']={k:v for k,v in decoded.items() if k!='action'}=={k:v for k,v in expected.items() if k!='action'}
            if result['kind_correct'] and prediction['kind']<2:
                a=np.array(decoded['action']).reshape(3,8);b=np.array(expected['action']).reshape(3,8)
                result['target_max_abs_error']=float(np.abs(a-b).max())
                result['arm_target_max_abs_error']=float(np.abs(a[:,:7]-b[:,:7]).max())
        except Exception as error:result.update(valid_request=False,error=str(error))
        rows.append(result)
    report=dict(scope='offline training-layout diagnostic; no physical performance claim',episode_selection=args.episode,checkpoint=args.checkpoint,metadata=metadata,elapsed=time.monotonic()-start,total=len(rows),kind_correct=sum(r['kind_correct'] for r in rows),valid_requests=sum(r['valid_request'] for r in rows),structural_match=sum(r.get('structural_match',False) for r in rows),rows=rows)
    with Path(args.output).open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ('rows','metadata')}))
if __name__=='__main__':main()
