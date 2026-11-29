"""Preserve strict fairness failures while collecting all attempted-run evidence.

The original verify_pair gate is called unchanged. A failed prefix is never
converted into a passed comparison or counted as autonomous model failure.
"""
from pathlib import Path
import hashlib,json,traceback
from audit_results import E,RUNS,read,rows,digest
from verify_results import verify_run,verify_pair

def main():
    assert (E/'queue.complete').exists(), 'All twelve attempts must terminate first'
    frozen=read(E/'frozen-inputs.json');frozen.update(read(E/'supplemental-inputs.json'))
    changed=[p for p,h in frozen.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
    runs={};errors={};identities=[]
    for seed in range(2026112201,2026112205):
        for model in ('R26','R33A','R33B'):
            name=f'{model}-{seed}'
            try:
                result=verify_run(RUNS/name);identities.append(result.pop('native_source'));runs[name]=result
            except Exception:errors[name]=traceback.format_exc()
    source_equal=bool(identities) and all(x==identities[0] for x in identities)
    pairs=[]
    for seed in range(2026112201,2026112205):
        try:pairs.append(verify_pair(seed))
        except AssertionError as exc:
            names=[f'{model}-{seed}' for model in ('R26','R33A','R33B')]
            records=[rows(RUNS/n/'retest') for n in names]
            stats=[read(E/'analysis'/(n+'.json')) for n in names]
            lengths=[min(33,len(x)) for x in records];n=min(lengths)
            payload=[digest([r['payload'] for r in rs[:n]]) for rs in records]
            execution=[digest([{k:r[k] for k in ('observation_step','end_step','returned_accepted')} for r in rs[:n]]) for rs in records]
            public=[s['prefix_public_sha'][:n] for s in stats]
            matches=dict(recorded_payload_equal=len(set(payload))==1,
                         recorded_execution_equal=len(set(execution))==1,
                         recorded_public_equal=all(v==public[0] for v in public[1:]))
            pairs.append(dict(seed=seed,passed=False,strict_gate_error=str(exc) or repr(exc),
                              classification='prefix_not_completed' if all(x<33 for x in lengths) else 'comparison_failed',
                              required_prefix_requests=33,recorded_prefix_requests=dict(zip(names,lengths)),
                              compared_partial_prefix_requests=n,partial_prefix_matches=matches,
                              autonomous_started={name:bool(stat['gate']) for name,stat in zip(names,stats)},
                              note='Partial-prefix equality is diagnostic only; the full comparison gate remains FAILED.'))
    evidence_passed=not changed and not errors and len(runs)==12 and source_equal
    fairness_passed=all(p['passed'] for p in pairs)
    result=dict(passed=evidence_passed and fairness_passed,evidence_passed=evidence_passed,
                full_four_layout_fairness_passed=fairness_passed,attempts_completed=12,runs=runs,
                pairs=pairs,eligible_layouts=[p['seed'] for p in pairs if p['passed']],
                frozen_files=len(frozen),changed_frozen_files=changed,source_equal=source_equal,errors=errors,
                scope='Strict full-prefix fairness and evidence integrity are separate. Prefix failures are not autonomous candidate-model failures.')
    (E/'final-verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
    if not evidence_passed:raise RuntimeError('Evidence validation failed; do not publish as verified')
    (E/'evidence-collection.complete').write_text('All twelve attempt records verified. Inspect final-verification.json: full four-layout fairness may have FAILED.\n')

if __name__=='__main__':main()
