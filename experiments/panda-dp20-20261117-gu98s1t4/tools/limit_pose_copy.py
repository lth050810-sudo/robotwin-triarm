"""Equivalent expert requests; pose reuse only where public release protocol needs it."""
import argparse,copy,hashlib,json
from pathlib import Path
import numpy as np

def relabel_record(record):
    r=copy.deepcopy(record)
    if not r['positive_label'] or r['label']['kind']>=2 or r['observation']['contact'].get('release_adjustment') is not None:return r
    label=r['label'];k=label['kind'];label['copy_pose']=[False]*3
    valid=np.asarray(label['continuous_valid']).copy()
    for i in range(3):valid[k*24+i*8:k*24+i*8+7]=True
    label['continuous_valid']=valid.tolist()
    return r

if __name__=='__main__':
    from policy.robofactory_dp_panda.codec import decode_payload
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    manifest=json.loads(a.manifest.read_text());checked=changed=0
    for e in manifest['episodes']:
        rows=[]
        for old in e['records']:
            new=relabel_record(old)
            if old['positive_label']:
                with np.load(old['observation_file']) as f:obs=dict(old['observation'],control_target=f['control_target'],ee=f['ee'])
                before=decode_payload(old['label'],obs);after=decode_payload(new['label'],obs)
                if before!=after:raise ValueError('Decoded expert request changed')
                checked+=1;changed+=new['label']['copy_pose']!=old['label']['copy_pose']
            rows.append(new)
        e['records']=rows
    manifest['derived_from_sha256']=hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    manifest['pose_copy_rule']='Only retain original pose reuse during public release_adjustment; other poses become continuous supervision'
    manifest['equivalent_positive_requests_checked']=checked
    with a.output.open('x') as f:json.dump(manifest,f,indent=2)
    print(json.dumps(dict(checked=checked,changed=changed,output=str(a.output))))
