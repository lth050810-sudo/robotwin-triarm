"""Create a content-verified lightweight delivery; keep full observations on server."""
from pathlib import Path
import argparse,hashlib,json,shutil,tarfile

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,allow_nan=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args();j=Path(a.job)
    result=json.loads((j/'evidence/final-results.json').read_text())
    assert result['passed'] is True and result['complete_episodes']==20 and result['post_export_input_recheck'] is True
    assert (j/'FINAL-REPORT.md').is_file()
    destination=j/'delivery';destination.mkdir(exist_ok=False)
    selected=set(j.glob('*.md'))|{j/'layouts.json',j/'source-freeze.json',j/'production-baseline.json'}
    selected.update(p for p in (j/'tools').glob('*.py'))
    selected.update(p for p in (j/'evidence').rglob('*') if p.is_file() and not p.is_symlink())
    selected.update(p for p in (j/'runs').iterdir() if p.is_file() and p.suffix in ('.json','.log','.yml'))
    for variant in ('teacher-v4','teacher-coalesce-v1','teacher-local-top-v1','teacher-local-base-v1','teacher-coalesce-v2'):
        selected.add(j/variant/'source-freeze.json')
        diff=json.loads((j/'evidence'/(variant+'-source-diff.json')).read_text())
        selected.update(j/variant/'src'/name for name in diff['changed_files'])
    native_names=('result.json','binding.json','timing.json','terminal.json','teacher-audit.json','progress.jsonl',
                  'contact-events.json','decisions/manifest.json','decisions/session.json','admission-seal.json',
                  'acceptance-review.json','planning-quality.json','replay-quality.json','collection/reference-plan.json','collection/run.json')
    for run in (j/'runs').iterdir():
        if not run.is_dir() or not run.name.startswith(('teacher-','reference-')):continue
        selected.update(run/name for name in native_names if (run/name).is_file())
    manifest={}
    for source in sorted(selected):
        assert source.is_file() and not source.is_symlink() and source.is_relative_to(j)
        relative=source.relative_to(j);target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True)
        before=sha(source);shutil.copy2(source,target)
        if sha(source)!=before or sha(target)!=before:raise ValueError('Delivery copy changed: '+str(source))
        manifest[str(relative)]=dict(source=str(source),bytes=source.stat().st_size,sha256=before)
    write(destination/'CONTENT-MANIFEST.json',dict(format='teacher20_delivery_v1',files=manifest,
          scope='Lightweight code/reports/results/logs only. Full RGB decisions and physical traces remain at sealed server paths.'))
    archive=j/'teacher20-delivery.tar.gz'
    with archive.open('xb') as raw:
        with tarfile.open(fileobj=raw,mode='w:gz') as tar:
            for path in sorted(destination.rglob('*')):
                if path.is_file():tar.add(path,arcname=str(path.relative_to(j)),recursive=False)
    with tarfile.open(archive,'r:gz') as tar:
        members=tar.getmembers();expected=set('delivery/'+n for n in manifest)|{'delivery/CONTENT-MANIFEST.json'}
        if {m.name for m in members}!=expected or len(members)!=len(expected):raise ValueError('Archive membership differs')
        for m in members:
            if not m.isfile() or Path(m.name).is_absolute() or '..' in Path(m.name).parts:raise ValueError('Unsafe archive member')
            expected_sha=sha(destination/'CONTENT-MANIFEST.json') if m.name=='delivery/CONTENT-MANIFEST.json' else manifest[m.name[len('delivery/'):]]['sha256']
            if hashlib.sha256(tar.extractfile(m).read()).hexdigest()!=expected_sha:raise ValueError('Archive contents differ')
    outputs=[j/'FINAL-REPORT.md',j/'evidence/final-results.json',archive,destination/'CONTENT-MANIFEST.json']
    receipt=dict(passed=True,files=len(manifest),archive_members=len(expected),outputs={str(p):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in outputs},
                 full_dataset_manifest=result['manifest'],full_dataset_manifest_sha256=result['manifest_sha256'])
    write(j/'delivery-receipt.json',receipt)
    print(json.dumps(receipt),flush=True)

if __name__=='__main__':main()
