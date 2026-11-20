"""Independent eligibility for mixed-origin recovery, never full-teacher status."""
import hashlib
from pathlib import Path


def origin_mask(rows, ledger, root, handoff_index):
    if (type(handoff_index) is not int or not 0 <= handoff_index < len(rows)-1
            or len(rows) != len(ledger)):
        raise ValueError('Missing unique model-to-teacher boundary')
    trigger = rows[handoff_index]
    feedback = trigger.get('feedback') or {}
    if (trigger.get('returned_accepted') is not False or feedback.get('accepted') is not False
            or feedback.get('executed_steps') != 0 or feedback.get('safety_abort') is not False
            or trigger['observation_step'] != trigger['end_step']):
        raise ValueError('Handoff is not an actual zero-step model rejection')
    mask=[]
    for i,(row,entry) in enumerate(zip(rows,ledger)):
        expected='model' if i <= handoff_index else 'teacher'
        names={f'decision-{i:06d}{suffix}' for suffix in ('.json','-request.json','.npz')}
        if (row['index'] != i or entry.get('index') != i or entry.get('origin') != expected
                or set(entry.get('artifacts',{})) != names):
            raise ValueError('Controller origin is missing, reordered or inconsistent with handoff')
        for name,digest in entry['artifacts'].items():
            if hashlib.sha256((Path(root)/name).read_bytes()).hexdigest() != digest:
                raise ValueError('Controller ledger is not bound to actual decision artifacts')
        mask.append(expected == 'teacher' and row.get('positive_label') is True)
    if not any(mask):raise ValueError('No accepted teacher recovery labels')
    return mask


def require_recovery_evidence(report):
    manifest=report.get('manifest') or {}
    if (report.get('error') is not None or report.get('learned_success') is not False
            or report.get('source_unchanged') is not True
            or any((report.get(k) or {}).get('passed') is not True for k in ('validation','physical','timing'))
            or manifest.get('completed') is not True or manifest.get('label_source') != 'interface_probe'
            or manifest.get('full_task_bc_candidate') is not False):
        raise ValueError('Recovery lacks complete independent evidence or misstates its origin')


def assess_recovery(trace, rows, ledger, terminal, geometry, initial_step, end_step, physics_calls):
    """Use original physical, contact and motion checks; require recovery coverage."""
    failures=[]; proof={}
    try:
        if (not trace or [r['step'] for r in trace] != list(range(initial_step+1,end_step+1))
                or physics_calls != end_step-initial_step):
            raise ValueError('Missing/unrecorded physical frames')
        if (not terminal.get('physical_task_success') or not terminal.get('all_arms_home')
                or terminal.get('pending') is not None or terminal.get('safety_abort')):
            raise ValueError('Physical stack/home/contact predicate failed')
        if len(rows) != len(ledger):raise ValueError('Missing actual controller ledger')
        accepted=[(e.get('teacher_label',''),r) for e,r in zip(ledger,rows)
                  if e['origin']=='teacher' and r['positive_label']]
        required=['approach_2:','close_chunk_','sync_prelift:','secure_hold','sync_lift:',
                  'park_waiting_green:','top_transfer:','top_staging:']
        required += [f'release_{i}_' for i in range(3)]+[f'withdraw_{i}:' for i in range(3)]
        if any(not any(name.startswith(prefix) for name,_ in accepted) for prefix in required):
            raise ValueError('Incomplete recovery operation coverage')
        import numpy as np
        from panda_teacher_evidence import validate_safety_samples
        from envs.task_support.stack_blocks_triarm.factory_criteria import FactorySpec
        from envs.task_support.stack_blocks_triarm.lifecycle import TaskReleaseObservation
        from stack_continuous_motion_quality import continuity_metrics
        from stack_top_motion_quality import segment_metrics
        observation=TaskReleaseObservation(goal_xy=geometry['goal_xy'],table_z=geometry['table_z'],spec=FactorySpec())
        previous=['FREE']*3; observed=False
        for row in trace:
            if not np.isfinite(np.asarray(row['poses'],float)).all():raise ValueError('Nonfinite physical pose')
            validate_safety_samples(row,previous);previous=row['states']
            observed=observation.observe(row['step'],.004,row['poses'],free=[s=='FREE' for s in row['states']],no_arm_contact=row['no_arm_contact'],fault=False)
        if not observed:raise ValueError('Independent released stack observation failed')
        proof['physical']=observation.monitor.last_result
        def interval(prefix):
            selected=[row for label,row in accepted if label.startswith(prefix)]
            if not selected:raise ValueError('Missing movement interval '+prefix)
            return max(selected[0]['observation_step'],trace[0]['step']),selected[-1]['end_step']
        a,b=interval('top_transfer:');horizontal=segment_metrics(trace,a,b);continuous=continuity_metrics(trace,a,b)
        c,d=interval('place_2_approach:');approach=segment_metrics(trace,c,d)
        e,f=interval('place_2:');setdown=segment_metrics(trace,e,f)
        proof['motion']=dict(horizontal=horizontal,continuity=continuous,approach=approach,setdown=setdown,nominal_setdown_s=(f-e)*.004)
        if (horizontal['z_span_m']>.002 or approach['upward_reversal_m']>.002
                or setdown['upward_reversal_m']>.002 or (f-e)*.004>1.5 or not continuous['passed']):
            raise ValueError('Original motion quality limits failed')
    except Exception as exc:failures.append(str(exc))
    return dict(passed=not failures,failures=failures,proof=proof)
