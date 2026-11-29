"""Archive completed evidence without following external asset/model symlinks."""
from pathlib import Path
import hashlib, json, shutil, tarfile
from audit_results import E, B, RUNS, read

CHUNK = 90 * 1024 * 1024

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def archive(source, cache, destination):
    name = source.name + '.tar.gz'
    tarpath = cache / name
    assert not tarpath.exists(), tarpath
    with tarfile.open(tarpath, 'w:gz', compresslevel=6, dereference=False) as tf:
        tf.add(source, arcname=source.name, recursive=True)
    members = []
    with tarfile.open(tarpath, 'r:gz') as tf:
        for m in tf:
            if m.isfile():
                data = tf.extractfile(m)
                h = hashlib.sha256()
                for block in iter(lambda: data.read(1024 * 1024), b''):
                    h.update(block)
                original = source.parent / m.name
                assert h.hexdigest() == sha(original), m.name
                members.append(dict(path=m.name, size=m.size, sha256=h.hexdigest()))
            elif m.issym():
                members.append(dict(path=m.name, symlink=m.linkname))
    parts = []
    if tarpath.stat().st_size <= CHUNK:
        target = destination / name
        shutil.copy2(tarpath, target)
        parts.append(dict(name=name, size=target.stat().st_size, sha256=sha(target)))
    else:
        with tarpath.open('rb') as f:
            i = 0
            while block := f.read(CHUNK):
                i += 1
                target = destination / (name + f'.part-{i:03}')
                with target.open('xb') as out:
                    out.write(block)
                parts.append(dict(name=target.name, size=len(block), sha256=sha(target)))
    result = dict(archive=name, sha256=sha(tarpath), size=tarpath.stat().st_size,
                  parts=parts, members=members)
    (destination / (source.name + '-manifest.json')).write_text(json.dumps(result, indent=2))
    print(source.name, result['size'], 'bytes', len(members), 'verified members', flush=True)
    return {k: v for k, v in result.items() if k != 'members'}

def main():
    assert (E / 'queue.complete').exists() and (E / 'evidence-collection.complete').exists()
    assert read(E / 'final-verification.json')['evidence_passed']
    assert (E / 'REPORT.md').exists(), 'Complete the reviewed report first'
    delivery = B / E.name / 'github-delivery'
    delivery.mkdir(exist_ok=False)
    cache = E / 'package-cache'
    cache.mkdir(exist_ok=False)
    archives = delivery / 'archives'
    archives.mkdir()
    inventory = []
    for seed in range(2026112201, 2026112205):
        for model in ('R26', 'R33A', 'R33B'):
            inventory.append(archive(RUNS / f'{model}-{seed}', cache, archives))
    inventory.append(archive(E / 'runtime-src', cache, archives))
    for source in E.iterdir():
        if source.is_file() and not source.name.startswith('package'):
            shutil.copy2(source, delivery / source.name)
    for name in ('analysis', 'before', 'prefix-diagnostics', 'superseded-before-correction'):
        if (E / name).exists():shutil.copytree(E / name, delivery / name)
    shutil.copy2(Path(__file__), delivery / Path(__file__).name)
    (delivery / 'archive-inventory.json').write_text(json.dumps(inventory, indent=2))
    meta=read(E/'round-status.json')
    (delivery / 'README.md').write_text(f'''# Protocol calibration evidence, started {meta['started_date']}

Round designation: **{meta['designation']}**. Do not mix superseded-round results with the corrected specified round.

Read [REPORT.md](REPORT.md) for the comparison and [REVIEW.md](REVIEW.md) for review findings.
`analysis/` has all autonomous-event scores and audit-only physical geometry. Prefix failures are separately marked; candidate-model scores are not applicable before autonomous handoff. `final-verification.json` separates evidence integrity from strict full-prefix fairness. Its overall `passed` may be false: partial-prefix matches do not turn failed full comparisons into passed ones. Read the report before interpreting any denominator.

`archives/` contains all twelve raw runs, including every recorded request, model-facing RGB/state NPZ, prediction/head scores, physical trace, and native terminal result. It also contains the frozen runtime source. External asset/model symlinks are preserved, not followed. Checkpoints are identified by their frozen hashes and Git provenance; checkpoints and external assets are not bundled here.

Check each archive/part against its manifest before extraction. If an archive is split, concatenate its `.part-001`, `.part-002`, ... files in that order to recreate the named `.tar.gz`, then verify its aggregate SHA-256. Extract only in a new directory. Manifest member hashes were checked against both archived bytes and original completed files before publication.

Original server experiment: `{E}`.
Shared evidence: `{B/E.name}`.
Code commit: `{meta['environment_commit']}`.
Python audit scripts use the original server layout and its installed runtimes; they are not a self-contained simulator installation.
''')
    hashes = {str(p.relative_to(delivery)): sha(p) for p in sorted(delivery.rglob('*')) if p.is_file()}
    (delivery / 'delivery-sha256.json').write_text(json.dumps(hashes, indent=2))
    print('DELIVERY', delivery, 'files', len(hashes), flush=True)

if __name__ == '__main__':
    main()
