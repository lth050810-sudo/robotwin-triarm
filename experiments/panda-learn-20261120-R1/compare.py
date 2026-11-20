from pathlib import Path
import hashlib,json
J=Path(__file__).resolve().parent;P=J.parent/'dp20-hold-MlmncE'
rd=lambda p:json.loads(p.read_text())
def ev(folder):
 d=folder/'retest'; hs=[json.loads(l) for l in (folder/'heads.jsonl').read_text().splitlines()];sig=[]
 for i,h in enumerate(hs):
    path=d/f'decisions/decision-{i:06}.json'
    if path.is_file():
        v=rd(path);sig.append((v['payload'],v['returned_accepted'],v['observation_step'],v['end_step']))
    else:sig.append(('not-submitted',rd(d/f'prediction-{i:06}.json')['prediction'] if (d/f'prediction-{i:06}.json').is_file() else None))
 return sig,hs
out={}
for seed in ('0','16','10'):
 for rep in 'ab':
    h=P/('MlmncE-s'+seed+rep);a=J/('lr1-raw'+seed+rep);n=J/('lr1-trained'+seed+rep)
    for tag,left,right in [('rules',h,a),('update',a,n)]:
        if not (right/'retest/result.json').exists():continue
        x,hx=ev(left);y,hy=ev(right);i=next((i for i,(u,v) in enumerate(zip(x,y)) if u!=v),min(len(x),len(y)) if len(x)!=len(y) else None)
        def short(z):
            if z is None:return None
            if len(z)!=4:return str(z[0])
            p=z[0];ar=p.get('requests',p.get('holding',[]));return [p.get('action_type') or ar[0]['op'],[a['arm'] for a in ar],bool(z[1]),z[3]-z[2]]
        out[tag+'-'+seed+rep]=dict(first=i,identical=i is None,left=short(x[i] if i is not None and i<len(x) else None),right=short(y[i] if i is not None and i<len(y) else None),left_len=len(x),right_len=len(y))
 for tag in ('raw','trained'):
    a=J/('lr1-'+tag+seed+'a');b=J/('lr1-'+tag+seed+'b')
    if (b/'retest/result.json').exists():out[tag+'-pair-'+seed]=ev(a)[0]==ev(b)[0]
(J/'comparison.json').write_text(json.dumps(out,indent=2))

