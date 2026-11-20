"""Validate new input equivalence and legacy compatibility on every source row."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--base-source',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.source))
    from policy.robofactory_dp_panda.observation import encode_observation,CAMERAS
    path=a.base_source/'policy/robofactory_dp_panda/observation.py'
    spec=importlib.util.spec_from_file_location('legacy_raw_observation',path);legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
    counts={};sources={}
    for episode in json.loads(a.manifest.read_text())['episodes']:
        count=0
        for row in episode['records']:
            file=Path(row['observation_file']);digest=hashlib.sha256(file.read_bytes()).hexdigest()
            assert digest==row['observation_sha256'];sources[str(file)]=digest
            with np.load(file,allow_pickle=False) as f:
                raw=dict(row['observation'],images={k:f[k] for k in CAMERAS},state=f['state'],control_target=f['control_target'],ee=f['ee'])
                old=legacy.encode_observation(raw,include_time=True)
                compat=encode_observation(raw,include_time=True)
                current=encode_observation(raw,include_time=True,rotation_representation='matrix6d')
                for k in old:np.testing.assert_array_equal(compat[k],old[k])
                flipped=dict(raw,ee=raw['ee'].copy());flipped['ee'][:,3:]*=-1
                alt=encode_observation(flipped,include_time=True,rotation_representation='matrix6d')
                for k in current:np.testing.assert_array_equal(current[k],alt[k])
                assert current['low'].shape==(110,) and np.isfinite(current['low']).all()
                count+=1
        counts[episode['id']]=count
    result=dict(passed=True,scope='Every real source observation; no raw artifacts, labels or actions modified',
        episodes=counts,total=sum(counts.values()),legacy_default_identical=True,equivalent_quaternion_inputs_identical=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),base_observation_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        new_observation_sha256=hashlib.sha256((a.source/'policy/robofactory_dp_panda/observation.py').read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),observations=sources)
    with a.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='observations'}))


if __name__=='__main__':main()
