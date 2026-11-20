from pathlib import Path
import argparse,hashlib,importlib.util,json,sys
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args();job=Path(a.job);sys.path.insert(0,str(job/'tools'))
from dataset_audit import META,expected_label,check_export_record
old=Path('/mnt/yy2607004_hs/robotwin-triarm/panda-dp-20261116-SayUOp/src')
baseline=json.loads((job/'evidence/exporter-baseline.json').read_text())
assert all(hashlib.sha256((old/n).read_bytes()).hexdigest()==h for n,h in baseline.items())
spec=importlib.util.spec_from_file_location('_pilot_codec',old/'policy/robofactory_dp_panda/codec.py');codec=importlib.util.module_from_spec(spec);spec.loader.exec_module(codec)
root=job/'runs/teacher-2026111701-v1';data=json.loads((job/'export-pilot1/manifest.json').read_text());assert len(data['episodes'])==1
episode=data['episodes'][0];assert episode['id']==root.name and episode['source_manifest_sha256']==hashlib.sha256((root/'decisions/manifest.json').read_bytes()).hexdigest()
positive=0
for i,record in enumerate(episode['records']):
    source=json.loads((root/'decisions'/f'decision-{i:06d}.json').read_text());issued=json.loads((root/'decisions'/f'decision-{i:06d}-request.json').read_text());metadata={k:issued['observation'][k] for k in META}
    target=Path(record['observation_file']);assert target==job/'export-pilot1'/root.name/f'decision-{i:06d}.npz'
    assert hashlib.sha256(target.read_bytes()).hexdigest()==record['observation_sha256']
    with np.load(target,allow_pickle=False) as dst,np.load(root/'decisions'/f'decision-{i:06d}.npz',allow_pickle=False) as src:
        assert set(dst.files)=={'head_camera','left_camera','right_camera','third_camera','state','control_target','ee'}
        assert all(np.array_equal(dst[n],src[n]) for n in dst.files)
        label=expected_label(source['payload'],dict(metadata,control_target=src['control_target'],ee=src['ee']),source['positive_label'],codec.encode_payload)
    check_export_record(record,i,source,metadata,label);positive+=source['positive_label']
result=dict(passed=True,episodes=1,records=len(episode['records']),positive=positive,manifest_sha256=hashlib.sha256((job/'export-pilot1/manifest.json').read_bytes()).hexdigest(),scope='single new full teacher export compatibility; not full20 completion or training')
with (job/'evidence/export-pilot1-check.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
