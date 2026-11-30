"""Archive completed qualification evidence; never starts or retries an episode."""
import argparse, collections, hashlib, json, shutil, subprocess, tarfile, time
from pathlib import Path
from summarize_qualification import summarize


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())
def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('experiment',type=Path)
    args=parser.parse_args();e=args.experiment
    shared=Path('/mnt/yy2607004_hs/robotwin-triarm')/e.name;matrix=shared/'qualification-v1'
    if not (matrix/'summary.json').exists():raise ValueError('Matrix is not terminal')
    analysis=summarize(matrix)
    if not analysis['complete']:raise ValueError('Some registered case launch records are missing')
    final=shared/'final';final.mkdir(exist_ok=False)
    write(final/'qualification-analysis.json',analysis)
    manifest_path=Path('/mnt/yy2607004_hs/robotwin-triarm/panda-onpolicy-R13/layouts.json')
    expected_layouts={r['episode_seed']:r['layout'] for r in read(manifest_path)['cases']}
    layout_bindings=[]
    for row in analysis['cases']:
        attempt=Path(row['path']);session=read(attempt/'decisions/session.json')
        binding=read(attempt/'binding.json');first=read(attempt/'decisions/decision-000000-request.json')
        expected=expected_layouts[row['layout_seed']]
        layout_bindings.append(dict(case=row['case'],passed=(session['layout']==expected
            and binding['arguments']['seed']==row['layout_seed']
            and first['observation']['goal_xy_m']==expected['stack_xy']),
            layout_id=session['layout']['layout_id'],goal_xy=first['observation']['goal_xy_m']))
    write(final/'layout-binding-audit.json',dict(passed=all(r['passed'] for r in layout_bindings),
          manifest_sha256=sha(manifest_path),cases=layout_bindings,
          note='2201 and 2202 intentionally share pickup starts and differ in stack goal. Manifest is audit-only, never a controller input.'))
    root=Path('/root/robotwin-triarm/RoboTwin-src');mirror=shared.parent/'RoboTwin-src'
    baseline=read(e/'protected-root-before.json')['files']
    altered=[name for name,value in baseline.items() if not (root/name).exists() or sha(root/name)!=value]
    mirror_altered=[name for name,value in baseline.items() if not (mirror/name).exists() or sha(mirror/name)!=value]
    names=['scripts/rgbd_prefix.py','scripts/rgbd_prefix_kinematics.py','scripts/run_rgbd_prefix.py',
           'tests/test_rgbd_prefix.py','tests/test_rgbd_prefix_kinematics.py']
    identity={name:dict(root=sha(root/name),mirror=sha(mirror/name),runtime=sha(e/'runtime-src'/name)) for name in names}
    sync=subprocess.run(['python3','/root/robotwin-sync/sync.py','status'],capture_output=True,text=True)
    service=subprocess.run(['sv','status','/opt/devmachine/init/service/robotwin-sync'],capture_output=True,text=True)
    verification=dict(checked_unix=time.time(),protected_file_count=len(baseline),changed_protected_files=altered,
        changed_protected_mirror_files=mirror_altered,
        new_source_identity=identity,three_source_copies_identical=all(len(set(v.values()))==1 for v in identity.values()),
        registered_inputs_changed=analysis['changed_registered_inputs'],regression=read(e/'regression-local-ik-result.json'),
        sync_status=sync.stdout,service_status=service.stdout,service_exit=service.returncode,
        qualification_passed=analysis['qualified'],model_runs_started=False,freeze_authorized=False)
    write(final/'final-verification.json',verification)
    groups={}
    for seed in sorted({c['layout_seed'] for c in analysis['cases']}):
        entries=[]
        for row in analysis['cases']:
            if row['layout_seed']!=seed or not row['gate_reached']:continue
            folder=Path(row['path']);gate=read(folder/'gate.json');warmup=read(folder/'warmup-gate.json')
            entries.append(dict(case=row['case'],prefix_requests=gate['prefix_requests'],sim_step=gate['sim_step'],
                measured_robot_ee=gate['robot_ee'],policy_input_hashes=warmup['inputs'],rng_hash=warmup['rng']))
        groups[str(seed)]=dict(successful_resets=entries,
            identical_policy_inputs=len(entries)>1 and all(x['policy_input_hashes']==entries[0]['policy_input_hashes'] for x in entries),
            physically_identical_takeover_proven=False)
    write(final/'takeover-repeat-comparison.json',groups)
    provenance=final/'provenance';provenance.mkdir()
    for file in e.iterdir():
        if file.is_file() and file.suffix in ('.json','.py','.md','.log'):
            shutil.copy2(file,provenance/file.name)
    shutil.copytree(e/'post-review-tools',provenance/'post-review-tools',ignore=shutil.ignore_patterns('__pycache__'))
    for name in names:
        dst=provenance/'native-candidate'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/name,dst)
    manifest=[]
    for file in sorted(shared.rglob('*')):
        if file.is_file() and final not in file.parents:
            manifest.append(dict(path=str(file.relative_to(shared)),bytes=file.stat().st_size,sha256=sha(file)))
    write(final/'raw-evidence-manifest.json',dict(files=manifest,total_bytes=sum(x['bytes'] for x in manifest)))
    bundle=shared/'qualification-summary-evidence.tar.gz'
    with tarfile.open(bundle,'x:gz') as archive:
        archive.add(final,arcname='final')
        for file in matrix.glob('*.json'):archive.add(file,arcname='qualification-v1/'+file.name)
        for parent in sorted((matrix/'runs').iterdir()):
            for file in parent.rglob('*'):
                if file.is_file() and (file.name in ('result.json','gate.json','handoff-audit.json','timing.json',
                    'vision.json','vision-refined.json','warmup-gate.json','launch-result.json','progress.jsonl','session.json')
                    or file.parent.name=='implementation'):
                    archive.add(file,arcname=str(file.relative_to(shared)))
    print(json.dumps(dict(passed=analysis['passed'],total=20,by_layout=analysis['by_layout'],
        final=str(final),bundle=str(bundle),bundle_bytes=bundle.stat().st_size,bundle_sha256=sha(bundle),
        raw_bytes=sum(x['bytes'] for x in manifest),protected_unchanged=not altered,
        new_source_copies_identical=verification['three_source_copies_identical']),indent=2))


if __name__=='__main__':main()
