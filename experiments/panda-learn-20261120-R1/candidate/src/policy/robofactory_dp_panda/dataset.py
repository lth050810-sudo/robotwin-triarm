"""Episode-bounded event windows; rejected events remain in the timeline."""
import json
from pathlib import Path
import numpy as np

class DecisionDataset:
    def __init__(self,manifest_path,split,horizon=8,n_obs_steps=3):
        if horizon!=8 or n_obs_steps!=3:raise ValueError('Schema v1 requires horizon 8 / observation history 3')
        self.split=split;self.horizon=horizon;self.n_obs_steps=n_obs_steps
        self.episodes=[e for e in json.loads(Path(manifest_path).read_text())['episodes'] if e['split']==split]
        self.index=[(e,i) for e in self.episodes for i in range(len(e['records']))]
        if not self.index:raise ValueError('Empty split')
    def __len__(self):return len(self.index)
    def __getitem__(self,index):
        episode,current=self.index[index];records=episode['records']
        positions=np.arange(current-2,current+6)
        ids=np.clip(positions,0,len(records)-1)
        rows=[records[int(i)] for i in ids]
        obs={};metadata=[]
        for row in rows[:3]:
            with np.load(row['observation_file'],allow_pickle=False) as f:
                for key in f.files:obs.setdefault(key,[]).append(f[key].copy())
            metadata.append(row['observation'])
        result=dict(obs={k:np.stack(v) for k,v in obs.items()},metadata=metadata,event_ids=ids,
                    valid=np.array([0<=p<len(records) and r['positive_label'] for p,r in zip(positions,rows)],dtype=bool))
        for key in ('kind','continuous','continuous_valid','members','support','duration'):
            result[key]=np.asarray([r['label'][key] for r in rows])
        for key in ('copy_pose','copy_grip'):
            result[key]=np.asarray([r['label'].get(key,[False]*3) for r in rows])
        result['continuous_valid']=result['continuous_valid'].astype(bool)&result['valid'][:,None]
        return result

def fit_train_normalizer(dataset):
    if dataset.split!='train':raise ValueError('Only train episodes may fit normalization')
    lo=np.full(48,np.inf);hi=np.full(48,-np.inf)
    for episode in dataset.episodes:
        for row in episode['records']:
            if not row['positive_label']:continue
            a=np.asarray(row['label']['continuous'],dtype=float);m=np.asarray(row['label']['continuous_valid'],dtype=bool)
            lo[m]=np.minimum(lo[m],a[m]);hi[m]=np.maximum(hi[m],a[m])
    absent=~np.isfinite(lo);lo[absent]=0;hi[absent]=0
    return dict(action_min=lo,action_max=hi,action_center=(lo+hi)/2,action_scale=np.where(hi-lo>1e-8,(hi-lo)/2,1.))
