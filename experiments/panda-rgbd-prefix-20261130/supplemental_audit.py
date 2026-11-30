"""Independent post-run checks omitted by v1's registered causal-input auditor.

Read-only on native attempts. Writes only a separate named report; it cannot
turn any original failed case into a pass or grant a freeze/model-run approval.
"""
import argparse, json, math
from pathlib import Path


def verify_hold_and_staging(rows,vision,measured_ee):
    expected=[dict(arm=f'arm_{i}',object=f'block_{i}',op='hold') for i in range(3)]
    holds=[r for r in rows if r['payload'].get('kind')=='contact'
           and any(q.get('op')=='hold' for q in r['payload'].get('requests',[]))]
    if len(holds)!=1:raise ValueError('Expected exactly one original three-arm secure hold')
    row=holds[0];payload=row['payload'];feedback=row['feedback']
    if not (payload.get('requests')==expected and payload.get('duration_steps')==200
            and row.get('returned_accepted') is True and feedback.get('accepted') is True
            and feedback.get('safety_abort') is False and feedback.get('executed_steps')==200
            and row['end_step']-row['observation_step']==200):
        raise ValueError('Secure hold did not complete 200 accepted physical steps for all arms')
    measurements=vision['measurements']
    if [m['color'] for m in measurements]!=['blue','red','green']:
        raise ValueError('Invalid vision identity order')
    red=measurements[1]['center_m']
    targets=[[-.01145,-.06201,.99015],[red[0],red[1],.99283],[.01106,.21510,1.00591]]
    if len(measured_ee)!=3 or any(len(p)!=7 for p in measured_ee):
        raise ValueError('Invalid measured robot EE shape')
    if not all(math.isfinite(v) for p in measured_ee+targets for v in p):
        raise ValueError('Nonfinite measured pose or visual target')
    errors=[[abs(measured_ee[i][j]-targets[i][j]) for j in range(3)] for i in range(3)]
    if max(v for p in errors for v in p)>.003:
        raise ValueError('Measured robot has not reached independently reconstructed staging targets')
    return dict(passed=True,secure_hold_steps=200,staging_axis_errors_m=errors,
                targets_reconstructed_from_visual_measurement_and_fixed_task_constants=True)


def audit_attempt(out):
    import numpy as np
    gate=json.loads((out/'gate.json').read_text())
    rows=[json.loads((out/'decisions'/f'decision-{i:06}.json').read_text()) for i in range(gate['prefix_requests'])]
    with np.load(out/'gate-observation.npz',allow_pickle=False) as data:ee=data['ee'].tolist()
    return verify_hold_and_staging(rows,json.loads((out/'vision-refined.json').read_text()),ee)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('matrix',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    cases=json.loads((a.matrix/'preregistration.json').read_text())['cases'];results=[]
    for case in cases:
        out=a.matrix/'runs'/case['id']/'attempt'
        if not (out/'gate.json').exists():
            results.append(dict(case=case['id'],passed=False,reason='No original gate'));continue
        try:result=audit_attempt(out)
        except Exception as error:result=dict(passed=False,error=repr(error))
        results.append(dict(case=case['id'],**result))
    report=dict(purpose='Supplemental read-only adjudication, not a new qualification attempt',
                changes_original_results=False,cases=results,passed=sum(r['passed'] for r in results))
    with a.output.open('x') as stream:json.dump(report,stream,indent=2)
    print(json.dumps(report))
