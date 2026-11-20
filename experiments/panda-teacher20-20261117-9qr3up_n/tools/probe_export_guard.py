"""Read-only current-input recheck plus an isolated, real decision mutation probe."""
from pathlib import Path
import argparse,hashlib,json,os,sys,tempfile

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args();j=Path(a.job)
    os.chdir(j/'src');sys.path[:0]=[str(j/'src'),str(j/'src/tests'),str(j/'tools')]
    import numpy as np
    from scripts.panda_learning import validate_decisions
    from finalize_dataset import sha,capture_export_anchors,final_input_recheck
    from source_variants import frozen_layouts
    old=json.loads((j/'evidence/original-four-anchors.json').read_text());paths=[Path(x) for x in old]
    for path in sorted((j/'runs').glob('teacher-*-v*')):
        if path.is_dir() and (path/'result.json').exists() and json.loads((path/'result.json').read_text()).get('passed') is True:
            paths.append(path)
    expected={c['episode_seed']:c['layout'] for c in frozen_layouts(j)['cases']}
    tools={p.name:sha(p) for p in (j/'tools').glob('*.py')};anchors=capture_export_anchors(j,paths)
    guard=final_input_recheck(j,paths,old,expected,tools,anchors)
    original=paths[0]/'decisions';original_manifest_sha=sha(original/'manifest.json')
    source=original/'decision-000000.npz';source_sha=sha(source)
    with tempfile.TemporaryDirectory(prefix='export-guard-isolated-',dir=j/'evidence') as td:
        temp=Path(td)
        for path in original.iterdir():
            if path.is_file():(temp/path.name).symlink_to(path)
        assert validate_decisions(temp,require_full=True)['passed'] is True
        target=temp/source.name
        assert target.is_symlink() and target.resolve()==source.resolve()
        target.unlink();target.write_bytes(source.read_bytes()+b'ISOLATED_EXPORT_MUTATION_PROBE')
        with np.load(source,allow_pickle=False) as src,np.load(target,allow_pickle=False) as changed:
            assert set(src.files)==set(changed.files) and all(np.array_equal(src[n],changed[n]) for n in src.files)
        assert sha(target)!=source_sha
        try:validate_decisions(temp,require_full=True)
        except ValueError as e:
            rejection=str(e)
            assert rejection=='Changed/missing decision artifact'
        else:raise AssertionError('Changed source was incorrectly accepted')
    assert sha(source)==source_sha and sha(original/'manifest.json')==original_manifest_sha
    result=dict(passed=True,current_accepted_inputs=guard['episodes'],final_input_guard=guard,
                isolated_real_npz_arrays_unchanged=True,changed_artifact_rejected=rejection,
                original_npz_and_manifest_unchanged=True,no_original_artifacts_modified=True)
    with (j/'evidence/export-final-guard-probe.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='final_input_guard'}),flush=True)

if __name__=='__main__':main()
