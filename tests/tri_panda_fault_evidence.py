"""Read-only verification of native negative-test measurements, not error text."""
import math


def assess_fault(kind,injection,feedback,samples,*,success,force_limit=10.,slip_limit=.003):
    result=dict(passed=False,kind=kind,injection_step=injection.get('sim_step'),stop_step=feedback.get('sim_step'))
    if (kind not in ('force','slip') or success or feedback.get('safety_abort') is not True
            or feedback.get('accepted') is not False
            or type(injection.get('sim_step')) is not int or type(feedback.get('sim_step')) is not int
            or feedback['sim_step']<injection['sim_step']):return result
    for sample in samples:
        if sample.get('arm')!='arm_0' or sample.get('step')!=feedback['sim_step']:continue
        values=([sample.get('invalid_finger',{}).get('force_N'),sample.get('support_sample',{}).get('force_N')]
                +[f.get('force_N') for f in sample.get('fingers',[])]) if kind=='force' else [sample.get('slip_m')]
        limit=force_limit if kind=='force' else slip_limit
        finite=[float(v) for v in values if type(v) in (float,int) and math.isfinite(v)]
        if finite and max(finite)>limit:
            result.update(passed=True,measured=max(finite),limit=limit,sample=sample)
            break
    return result
