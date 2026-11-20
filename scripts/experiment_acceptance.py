"""Offline experiment acceptance. Never grants or changes runtime authority."""
import math

def assess(run,timing):
    failures=set();counts=dict(collision_rejected=0,internal_query_timeout=0,outer_query_overrun=0)
    episodes=run.get('episodes',[])
    if not episodes:failures.add('missing_evidence')
    if 'seeds' in run and [r.get('seed') for r in episodes]!=run['seeds']:
        failures.add('episode_evidence_incomplete')
    for row in episodes:
        phases=row.get('phases',{});blocked=row.get('layout_generation')=='failed'
        if blocked:failures.add('layout_generation_failed')
        for name in ('planning','replay'):
            phase=phases.get(name)
            if phase is None:
                failures.add('physical_task_not_run' if blocked else 'physical_evidence_missing')
            elif phase.get('passed') is False:
                failures.add('physical_task_failed');blocked=True
            elif phase.get('passed') is not True:failures.add('physical_evidence_missing')
        checks=row.get('data_checks',{})
        for key in ('instruction','export'):
            if checks.get(key)=='failed':failures.add(key+'_failed')
        data=row.get('data_validation');cache=row.get('cache_validation');panda=row.get('panda_data_validation')
        values={'hdf5':data,'raw':cache,'panda':panda}
        for key,value in values.items():
            status=checks.get(key)
            if status=='failed':
                failures.add('data_verification_failed');continue
            if status=='not_run':
                failures.add('data_verification_not_run');continue
            if status not in (None,'passed'):
                failures.add('data_verification_missing');continue
            if value is None:
                failures.add('data_verification_not_run' if blocked else 'data_verification_missing');continue
            if key=='hdf5':
                valid=(value.get('passed') is not False and value.get('recording_schema_version')==2
                       and type(value.get('transitions')) is int and value['transitions']>0)
            elif key=='raw':
                valid=(value.get('matched') is True and isinstance(data,dict)
                       and value.get('transitions_compared')==data.get('transitions'))
            else:valid=value.get('passed') is True
            if not valid:failures.add('data_verification_failed')
    if run.get('source_unchanged') is not True:failures.add('source_changed_or_unverified')
    if (run.get('passed') is not True or any(row.get('passed') is not True for row in episodes)) and not failures:
        failures.add('collection_failed')
    timing_result=assess_timing(timing)
    failures.update(timing_result['failures']);counts=timing_result['counts']
    return dict(format='stack_experiment_acceptance_v2',passed=not failures,failures=sorted(failures),counts=counts,
                scope='offline_experiment_gate_not_runtime_safety_rule')


def assess_timing(timing,*,require_preflight=False):
    """Same query acceptance for non-HDF teacher runs; no fabricated collection phases."""
    failures=set();counts=dict(collision_rejected=0,internal_query_timeout=0,outer_query_overrun=0)
    try:
        budget=timing['current_budget_s'];q=timing['current_returns']
        if budget!=.1 or type(q['calls']) is not int or q['calls']<=0 or type(q['rejected']) is not int or not 0<=q['rejected']<=q['calls'] or type(q['outliers']) is not list:
            raise ValueError('Invalid timing coverage')
        classified=0
        for row in q['outliers']:
            wall=row['wall_s'];inner=row.get('inner_elapsed_s')
            if type(wall) not in (int,float) or not math.isfinite(wall) or wall<0:
                raise ValueError('Invalid wall clock evidence')
            if inner is not None and (type(inner) not in (int,float) or not math.isfinite(inner) or inner<0):
                raise ValueError('Invalid inner clock evidence')
            if wall>=budget:counts['outer_query_overrun']+=1
            if row.get('accepted') is False:
                text=str(row.get('reason',''))+' '+str(row.get('detail',''))
                if (inner is not None and inner>=budget) or any(s in text.lower() for s in ('deadline','timeout','time budget')):
                    counts['internal_query_timeout']+=1;classified+=1
                elif 'collision' in text.lower():
                    counts['collision_rejected']+=1;classified+=1
            elif row.get('accepted') is not True:raise ValueError('Missing query decision')
        if q['rejected']>classified:failures.add('unclassified_query_rejection')
    except (KeyError,TypeError,ValueError):failures.add('missing_or_invalid_timing_evidence')
    failures.update(k for k,v in counts.items() if v)
    if require_preflight:
        try:
            pre=timing['statistics']['preflight'];elapsed=pre['max_wall_s']
            if timing['preflight_budget_s']!=15. or type(pre['calls']) is not int or pre['calls']<=0 or type(elapsed) not in (int,float) or not math.isfinite(elapsed) or elapsed<0:raise ValueError('Invalid preflight evidence')
            if elapsed>=15.:failures.add('outer_preflight_overrun')
        except (KeyError,TypeError,ValueError):failures.add('missing_or_invalid_preflight_evidence')
    return dict(passed=not failures,failures=sorted(failures),counts=counts)
