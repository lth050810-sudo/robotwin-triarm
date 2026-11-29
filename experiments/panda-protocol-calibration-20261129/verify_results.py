"""Final evidence gate, independent of policy success; no simulation or model calls."""
from pathlib import Path
import gzip,json,hashlib
import numpy as np
from audit_results import E,B,RUNS,read,rows,logs,digest,public_hash

def strict_trace(path,start,end):
    # Deliberately read the complete JSON, including its closing delimiter.
    # A truncated array must fail even if earlier frames were usable for scoring.
    def invalid(value):raise ValueError('Nonfinite JSON value: '+value)
    with gzip.open(path,'rt') as f:data=json.load(f,parse_constant=invalid)
    assert isinstance(data,list) and len(data)==end-start,('trace coverage',len(data),start,end)
    assert [r['step'] for r in data]==list(range(start+1,end+1)), 'trace steps not continuous'
    return data

def verify_run(run):
    d=run/'retest';r=read(d/'result.json');rs=rows(d)
    assert r['source_unchanged'] and r['validation']['passed'], 'source or decision integrity failure'
    assert rs, 'no recorded actions'
    assert all(x['index']==i for i,x in enumerate(rs))
    assert all(x['observation_step']==rs[i-1]['end_step'] for i,x in enumerate(rs) if i)
    assert all(x['end_step']-x['observation_step']==x['feedback']['executed_steps'] for x in rs)
    start,end=rs[0]['observation_step'],rs[-1]['end_step']
    data=strict_trace(d/'physical_trace.json.gz',start,end)
    assert r['recorded_physics_calls']==len(data)==sum(x['feedback']['executed_steps'] for x in rs)
    preds=[read(p) for p in sorted(d.glob('prediction-*.json'))];heads=logs(run/'heads.jsonl')
    assert len(preds)==len(heads) and len(rs)<=len(preds)<=len(rs)+1
    for i in range(33,len(preds)):
        assert preds[i]['prediction']['kind']==heads[i]['selected_kind']
        assert int(np.argmax(heads[i]['selection_logits']))==heads[i]['selected_kind']
    for i in range(len(rs)):
        obs=read(d/'decisions'/f'decision-{i:06}-request.json')['observation']
        reason=(obs.get('previous_result') or {}).get('reason')
        assert reason is None or set(reason)=={'code'}, ('numeric/extra reason',i,reason)
    summary=read(E/'analysis'/(run.name+'.json'))
    assert summary['frames']==len(data) and not summary['trace_discontinuities'] and not summary['gap_leaks']
    return dict(frames=len(data),decisions=len(rs),predictions=len(preds),passed=True,
                native_source=read(d/'binding.json')['native_source_sha256'])

def verify_pair(seed):
    runs=[RUNS/f'{model}-{seed}' for model in ('R26','R33A','R33B')]
    stats=[read(E/'analysis'/(p.name+'.json')) for p in runs]
    prefix=B/'panda-handoff-R11/0-R8/retest'
    expected=rows(prefix)[:33]
    for run in runs:
        rs=rows(run/'retest');assert len(rs)>=33, 'prefix did not complete'
        assert [r['payload'] for r in rs[:33]]==[r['payload'] for r in expected]
    fields=['prefix_payload_sha','prefix_execution_sha','prefix_public_sha','gate','gate_physics']
    matches={k:all(s[k]==stats[0][k] for s in stats[1:]) for k in fields}
    assert all(s['gate'] and s['gate_physics'] for s in stats)
    xyz=all(np.array_equal(np.load(runs[1]/'grids'/f'{i}.npy'),np.load(runs[2]/'grids'/f'{i}.npy')) for i in range(31,34))
    assert all(matches.values()) and xyz,(seed,matches,xyz)
    return dict(seed=seed,passed=True,matches=matches,geometry_models_initial_xyz_equal=xyz)

def main():
    frozen=read(E/'frozen-inputs.json')
    frozen.update(read(E/'supplemental-inputs.json'))
    changed=[p for p,h in frozen.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
    assert not changed,changed
    runs={}
    for seed in range(2026112201,2026112205):
        for model in ('R26','R33A','R33B'):
            name=f'{model}-{seed}';runs[name]=verify_run(RUNS/name)
    identities=[r.pop('native_source') for r in runs.values()]
    assert all(x==identities[0] for x in identities)
    pairs=[verify_pair(seed) for seed in range(2026112201,2026112205)]
    result=dict(passed=True,runs=runs,pairs=pairs,frozen_files=len(frozen),source_equal=True,
                scope='evidence and fairness verification; per-run model success is reported separately')
    (E/'final-verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
