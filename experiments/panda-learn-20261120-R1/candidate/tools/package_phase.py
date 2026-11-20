"""Exclusive compact evidence/source delivery; full RGB and weights stay remote."""
import argparse
import hashlib
import json
import tarfile
from datetime import datetime,timezone
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--phase',choices=['recovery','rotation6d'],required=True);a=p.parse_args();root=a.root.resolve()
    if a.phase=='recovery':
        runs=['model-state-consistency-v1-sample42','recovery-v1-seed0-sample42','model-recovery-v1-seed0-sample42','model-recovery-state-matched-v1-seed0-sample42']
        trains=['train-recovery-v1','train-recovery-state-v1','train-recovery-state-matched-v1']
        docs=['README.md','RECOVERY-PLAN.md','RECOVERY-PROGRESS.md','RECOVERY-REPORT.md','recovery-results-v1.json','data-recovery-v1/manifest.json']
        evidence_patterns=['recovery*','model-recovery*','train-recovery*','state-consistency*']
    else:
        runs=['model-state6d-v1-seed0-sample42'];trains=['train-state6d-v1']
        docs=['PLAN.md','PROGRESS.md','REPORT.md','rotation6d-results-v1.json']
        evidence_patterns=['*.json','*.log']
    for name in runs:
        if not (root/name/'result.json').is_file():raise ValueError('Run incomplete: '+name)
    files=set()
    def add(path):
        if not path.is_file() or path.is_symlink():return
        relative=path.relative_to(root)
        if '__pycache__' in relative.parts or path.suffix in ('.pt','.npz') or path.name.endswith('.tar.gz'):return
        if root not in path.resolve().parents:raise ValueError('Artifact escapes delivery root')
        files.add(relative.as_posix())
    for directory in ('src/policy/robofactory_dp_panda','tools'):
        for path in (root/directory).glob('*.py'):add(path)
    for path in (root/'src/tests').glob('test_panda_dp*.py'):add(path)
    add(root/'src/scripts/run_panda_dp.py')
    for name in runs+trains:
        for path in (root/name).rglob('*'):add(path)
    for pattern in evidence_patterns:
        for path in (root/'evidence').glob(pattern):add(path)
    for name in docs:
        if not (root/name).is_file():raise ValueError('Missing delivery document: '+name)
        add(root/name)
    manifest_path=root/f'{a.phase}-delivery-manifest-v1.json'
    archive=root/'evidence'/f'{a.phase}-delivery-20261117-v1.tar.gz'
    if manifest_path.exists() or archive.exists():raise FileExistsError('Delivery already exists')
    manifest=dict(scope='Compact evidence and source; full raw NPZ/RGB and checkpoints remain at original remote paths',phase=a.phase,root=str(root),created=datetime.now(timezone.utc).isoformat(),generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        artifacts={name:dict(sha256=hashlib.sha256((root/name).read_bytes()).hexdigest(),size=(root/name).stat().st_size) for name in sorted(files)})
    with manifest_path.open('x') as f:json.dump(manifest,f,indent=2)
    with archive.open('xb') as stream:
        with tarfile.open(fileobj=stream,mode='w:gz') as tar:
            for name in sorted(files):tar.add(root/name,arcname=name,recursive=False)
            tar.add(manifest_path,arcname=manifest_path.name,recursive=False)
    print(json.dumps(dict(archive=str(archive),size=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=len(files),manifest=str(manifest_path))))


if __name__=='__main__':main()
