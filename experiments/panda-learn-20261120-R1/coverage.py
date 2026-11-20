"""Teacher-forced audit. Never imported by rollout. Cache only checkpoint representations and public history."""
from pathlib import Path
import json,sys,hashlib,collections
import numpy as np
import torch
J=Path(__file__).resolve().parent
sys.path[:0]=[str(J/'candidate/src'),str(J/'candidate/upstream')]
from policy.robofactory_dp_panda.train import load_checkpoint
from policy.robofactory_dp_panda.observation import encode_observation,CAMERAS
spec=json.loads((J.parent/'panda-dp20-20261117-gu98s1t4/SPEC.json').read_text())
man=Path(spec['manifest']);assert hashlib.sha256(man.read_bytes()).hexdigest()==spec['manifest_sha256']
net,_=load_checkpoint(J/'candidate/qpos.pt','cuda');net.eval();torch.set_num_threads(2)
report=[];allrows=[]
with torch.no_grad():
 for e in json.loads(man.read_text())['episodes']:
    if e['split']!='train':continue
    rs=e['records'];hold=[i for i,r in enumerate(rs) if r['positive_label'] and r['label']['kind']==4]; assert len(hold)==1
    frames=[];out=[];hist=[]
    for i,r in enumerate(rs):
        o=r['observation'];p=Path(r['observation_file'])
        with np.load(p) as f:a=encode_observation(dict(o,images={k:f[k] for k in CAMERAS},state=f['state'],ee=f['ee'],control_target=f['control_target']),True,'matrix6d')
        frames.append({k:torch.from_numpy(v).cuda() for k,v in a.items()});frames=frames[-3:]
        seq=[frames[0]]*(3-len(frames))+frames
        ctx=net.features({k:torch.stack([f[k] for f in seq])[None] for k in frames[0]});heads=net.heads(ctx);logits=heads[0][0,2];pred=int(logits.argmax()); lab=r['label'];states=list(o['contact']['states'].values())
        phase=('other' if not all(v=='HELD' for v in states) else 'pre' if i<hold[0] else 'secure' if i==hold[0] else 'post')
        out.append(dict(i=i,phase=phase,k=lab['kind'],pred=pred,pos=r['positive_label'],members=lab['members'],predmembers=net.decode_members(heads[1][0,2],pred).cpu().tolist()))
        allrows.append((e['id'],i,r['positive_label'],lab['kind'],phase,ctx[0].cpu().numpy(),logits.cpu().numpy(),np.array(hist[-4:] if len(hist)>=4 else [-1]*(4-len(hist))+hist,dtype=int)))
        hist.append(lab['kind'] if r['positive_label'] else -2)
    report.append(dict(id=e['id'],rows=out));print(e['id'],len(out),flush=True)
assert len(report)==20
(J/'coverage.json').write_text(json.dumps(report))
np.savez_compressed(J/'teacher-cache.npz',**{k:np.array(v) for k,v in zip(['ep','i','pos','kind','phase','ctx','logits','past'],zip(*allrows))})

