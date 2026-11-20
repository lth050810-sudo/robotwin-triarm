"""Audit utilities for real teacher requests; not a model action adapter."""
from pathlib import Path
import ast,gzip,json,hashlib,copy,math
from scripts.panda_layout import validate_layout

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def validate_geometry_binding(layout,witness,measured):
    validate_layout(layout)
    if witness['starts']!=layout['starts'] or witness['stack_xy']!=layout['stack_xy']:
        raise ValueError('Reference layout/goal differs from requested development scene')
    if len(measured)!=3 or any(len(p)!=3 for p in measured):raise ValueError('Missing measured reference starts')
    if any(not math.isfinite(v) for p in measured for v in p):raise ValueError('Invalid measured reference starts')
    if any(abs(measured[i][j]-layout['starts'][i][j])>2e-6 for i in range(3) for j in range(2)):
        raise ValueError('Reference physical starts differ from layout')
    if any(abs(p[2]-.765)>2e-6 for p in measured):raise ValueError('Reference initial height differs')

class RecordedPhysics:
    def __init__(self,task):
        self.active=False;self.calls=0;original=task._step_scene
        def guarded(*args,**kwargs):
            if not self.active:raise ValueError('Unrecorded physical step forbidden after initialization')
            self.calls+=1;return original(*args,**kwargs)
        task._step_scene=guarded
    def step(self,session,payload):
        if self.active:raise ValueError('Nested recording boundary')
        self.active=True
        try:return session.step(payload)
        finally:self.active=False

def load_reference(case,runtime_metadata,*,stride=100):
    from tri_panda_policy_script import build_script,validate_reference_identity
    reference=Path(case['reference']);artifacts=case['reference_sha256']
    for name,h in artifacts.items():
        if sha(reference/name)!=h:raise ValueError('Reference artifact changed: '+name)
    report=json.loads((reference/'result.json').read_text())
    if not all(report.get(k) is True for k in ('passed','physical_passed','full_task_passed','finalized')):
        raise ValueError('Reference expert evidence not accepted')
    binding=case['geometry_witness'];wpath=Path(binding['path'])
    if sha(wpath)!=binding['sha256']:raise ValueError('Reference geometry witness changed')
    if binding['kind']=='timing_layout_records':
        records=json.loads(wpath.read_text())['layout_records'];matches=[r for r in records if r['phase']=='planning']
        if len(matches)!=1:raise ValueError('Missing unique planning layout witness')
        old=matches[0]['case'];witness=dict(starts=old['starts'],stack_xy=old['stack_xy'])
    elif binding['kind']=='fixed_source':
        tree=ast.parse(wpath.read_text());values=[ast.literal_eval(n.value) for c in tree.body if isinstance(c,ast.ClassDef) and c.name=='FactoryProbe' for n in c.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='STACK_XY' for t in n.targets)]
        if len(values)!=1:raise ValueError('Missing fixed reference goal')
        from scripts.panda_layout import STARTS
        witness=dict(starts=copy.deepcopy(STARTS),stack_xy=list(values[0]))
    else:raise ValueError('Unsupported geometry witness')
    initial=next(s for s in report['stages'] if s['label']=='initial')
    validate_geometry_binding(case['layout'],witness,initial['poses'])
    with gzip.open(reference/'commands.json.gz','rt') as f:commands=json.load(f)
    if commands.get('completed') is not True:raise ValueError('Incomplete reference command journal')
    normalized=copy.deepcopy(report);normalized['resolved_config']=dict(robot_metadata=commands['robot_metadata'])
    validate_reference_identity(normalized,runtime_metadata)
    from stack_top_motion_quality import validate_transfer_events
    validate_transfer_events([e for e in report['contact_events'] if e.get('event')=='top_cartesian_plan'],commands['controls'])
    del commands
    with gzip.open(reference/'physical_trace.json.gz','rt') as f:trace=json.load(f)
    script,scales=build_script(trace,normalized,stride=stride,stage='full')
    script,motion_partition=partition_top_transfer(script,trace,report['contact_events'])
    script,nominal_partition=partition_nominal_setdown(script,trace,report['contact_events'])
    motion_partition.update(nominal_partition)
    from panda_teacher_local_base import annotate_local_base
    script,final_descent_targets=annotate_local_base(script,case['episode_seed'])
    return script,dict(motion_partition=motion_partition,reference=str(reference),hashes=artifacts,geometry_witness=binding,
        final_descent_targets=final_descent_targets,teacher_geometry='privileged current two-target nominal-base geometry/local IK; private audit only; unchanged public observations',
        normalization='robot metadata read from actual command journal; targets are teacher candidates, never historic policy labels',gripper_scales=scales)

def assess_teacher(trace,rows,labels,terminal,geometry,initial_step,end_step):
    """Independent saved evidence checks; never sets environment success."""
    import numpy as np
    from envs.task_support.stack_blocks_triarm.factory_criteria import FactorySpec,ReleaseObservation
    from stack_continuous_motion_quality import continuity_metrics
    from stack_top_motion_quality import segment_metrics
    failures=[];proof={}
    try:
        if not trace or [r['step'] for r in trace]!=list(range(initial_step+1,end_step+1)):
            raise ValueError('Missing/unrecorded physical frames')
        if len(labels)!=len(rows) or not rows:raise ValueError('Missing request audit')
        if not terminal.get('physical_task_success') or not terminal.get('all_arms_home'):
            raise ValueError('Physical stack/home predicate failed')
        accepted=[(label,row) for label,row in zip(labels,rows) if row['positive_label']]
        names=[label for label,row in accepted]
        required=['approach_0:','approach_1:','approach_2:','close_chunk_', 'sync_prelift:','secure_hold','sync_lift:', 'park_waiting_green:', 'top_transfer:', 'top_staging:']
        required += [f'release_{i}_' for i in range(3)]+[f'withdraw_{i}:' for i in range(3)]
        missing=[p for p in required if not any(n.startswith(p) for n in names)]
        if missing:raise ValueError('Incomplete operation coverage: '+str(missing))
        previous_states=['FREE']*3
        for row in trace:
            if not np.isfinite(np.asarray(row['poses'],float)).all():raise ValueError('Nonfinite physical poses')
            validate_safety_samples(row,previous_states);previous_states=row['states']
        from envs.task_support.stack_blocks_triarm.lifecycle import TaskReleaseObservation
        observation=TaskReleaseObservation(goal_xy=geometry['goal_xy'],table_z=geometry['table_z'],spec=FactorySpec())
        observed=False
        for r in trace:
            observed=observation.observe(r['step'],.004,r['poses'],free=[v=='FREE' for v in r['states']],no_arm_contact=r['no_arm_contact'],fault=False)
        if not observed:raise ValueError('Independent released physical observation failed')
        proof['physical']=observation.monitor.last_result
        def interval(prefix):
            rr=[r for label,r in accepted if label.startswith(prefix)]
            if not rr:raise ValueError('Missing motion interval '+prefix)
            return rr[0]['observation_step'],rr[-1]['end_step']
        # Use existing numerical limits on actual full transfer, including request boundaries.
        a,b=interval('top_transfer:');a=max(a,trace[0]['step'])
        horizontal=segment_metrics(trace,a,b);continuous=continuity_metrics(trace,a,b)
        c,d=interval('place_2_approach:');approach=segment_metrics(trace,max(c,trace[0]['step']),d)
        e,f=interval('place_2:');setdown=segment_metrics(trace,max(e,trace[0]['step']),f)
        proof['motion']=dict(horizontal=horizontal,continuity=continuous,approach=approach,setdown=setdown,nominal_setdown_s=(f-e)*.004,
            limits=dict(horizontal_span_m=.002,upward_reversal_m=.002,nominal_setdown_s=1.5))
        if horizontal['z_span_m']>.002 or approach['upward_reversal_m']>.002 or setdown['upward_reversal_m']>.002 or (f-e)*.004>1.5 or not continuous['passed']:
            failures.append('motion_quality_failed')
    except Exception as error:failures.append(str(error))
    return dict(passed=not failures,failures=failures,proof=proof)

def partition_top_transfer(script,trace,events):
    """Separate reference-defined preparatory raise from horizontal transfer before execution."""
    ev=[e for e in events if e.get('event')=='top_cartesian_plan' and e.get('phase')=='top_transfer']
    if len(ev)!=2:raise ValueError('Expected one raise and one continuous horizontal reference control')
    lift,horizontal=ev
    lateral=lambda e:math.hypot(e['target_pose'][0]-e['start_pose'][0],e['target_pose'][1]-e['start_pose'][1])
    if lateral(lift)>.01 or lateral(horizontal)<=.01 or lift['step']+lift['frames']!=horizontal['step']:
        raise ValueError('Reference raise/horizontal boundary is not declared and contiguous')
    boundary=horizontal['step'];matches=[r for r in trace if r['step']==boundary]
    if len(matches)!=1:raise ValueError('Missing exact reference raise endpoint')
    row=matches[0];end=horizontal['step']+horizontal['frames'];answer=[];inserted=False
    for packet in copy.deepcopy(script):
        label=packet['label']
        if label.startswith('top_transfer:'):
            step=int(label.split(':')[1])
            if not lift['step']<step<=end:raise ValueError('Candidate outside reference transfer interval')
            if step<=boundary:
                packet['label']='top_raise:'+str(step)
                if step==boundary:inserted=True
            elif not inserted:
                action=[]
                for i in range(3):
                    action.extend(row['arm_feedback'][i]['tracking']['target']);action.append(min(1.,max(0.,row['jaws'][i]['targets'][0]/.04)))
                answer.append(dict(kind='move',action_type='qpos',action=action,holding=[],support_arms=packet.get('support_arms',[]),label='top_raise:'+str(boundary)));inserted=True
        answer.append(packet)
    if not inserted or not any(p['label'].startswith('top_transfer:') for p in answer):raise ValueError('Incomplete partitioned transfer')
    return answer,dict(horizontal_reference_start=boundary,horizontal_reference_end=end,raise_endpoint_explicit=True,
        source='declared expert Cartesian control boundary, frozen before teacher execution')

def source_identity(root):
    root=Path(root)
    return {str(p.relative_to(root)):sha(p) for directory in ('envs','envs_gen','scripts','tests','env_cfg','description')
            for p in sorted((root/directory).rglob('*')) if p.is_file() and p.suffix in ('.py','.yml','.yaml','.json')}

def matrix_passed(rows,expected):
    return ([r.get('seed') for r in rows]==list(expected) and all(r.get('passed') is True and r.get('source_unchanged') is True for r in rows))

def validate_safety_samples(row,previous_states):
    states=row.get('states');samples=row.get('samples');allowed=('FREE','CLOSING','HELD','RELEASING')
    if not isinstance(states,list) or len(states)!=3 or any(s not in allowed for s in states) or not isinstance(samples,list) or len(samples)!=3:
        raise ValueError('Missing three-arm safety sample/state slots')
    def bounded(value,limit):
        return type(value) in (int,float) and math.isfinite(value) and 0<=value<=limit
    for i,sample in enumerate(samples):
        state=states[i]
        if sample is None:
            if state!='FREE':raise ValueError('Missing active grasp evidence')
            continue
        if not isinstance(sample,dict) or sample.get('step')!=row['step'] or sample.get('arm')!='arm_'+str(i):raise ValueError('Contact identity/clock mismatch')
        recorded=sample.get('state')
        transition=(state=='HELD' and recorded=='CLOSING' and previous_states[i]=='CLOSING') or (state=='FREE' and recorded=='RELEASING' and previous_states[i]=='RELEASING')
        if recorded!=state and not transition:raise ValueError('Invalid contact acquisition/release transition')
        fingers=sample.get('fingers')
        if not isinstance(fingers,list) or len(fingers)!=2:raise ValueError('Missing two-finger safety evidence')
        for finger in fingers:
            if not isinstance(finger,dict) or not bounded(finger.get('force_N'),10.) or not bounded(finger.get('depth_m'),.001):raise ValueError('Missing/nonfinite/overlimit finger force or depth')
        if recorded=='HELD':
            if not bounded(sample.get('slip_m'),.003) or not bounded(sample.get('turn_rad'),.05):raise ValueError('Missing/nonfinite/overlimit held slip/turn')
        support=sample.get('support_sample')
        if support is not None:
            if support.get('step')!=row['step'] or not bounded(support.get('force_N'),10.):raise ValueError('Invalid support force evidence')
            points=support.get('points')
            if not isinstance(points,list):raise ValueError('Missing support separation evidence')
            for point in points:
                v=point.get('separation')
                if type(v) not in (int,float) or not math.isfinite(v) or v<-.001:raise ValueError('Invalid support depth evidence')

def partition_nominal_setdown(script,trace,events):
    nominal=[e for e in events if e.get('event')=='local_setdown_plan' and e.get('arm')=='arm_2' and e.get('feedback') is False]
    if len(nominal)!=1:raise ValueError('Missing unique reference nominal setdown')
    boundary=nominal[0]['step'];matches=[r for r in trace if r['step']==boundary]
    if len(matches)!=1:raise ValueError('Missing exact nominal start reference sample')
    row=matches[0];answer=[];inserted=False
    for packet in copy.deepcopy(script):
        if packet['label'].startswith('place_2:'):
            step=int(packet['label'].split(':')[1])
            if step<=boundary:
                packet['label']='place_2_approach:'+str(step)
                if step==boundary:inserted=True
            elif not inserted:
                action=[]
                for i in range(3):
                    action.extend(row['arm_feedback'][i]['tracking']['target']);action.append(min(1.,max(0.,row['jaws'][i]['targets'][0]/.04)))
                answer.append(dict(kind='move',action_type='qpos',action=action,holding=[],support_arms=packet.get('support_arms',[]),label='place_2_approach:'+str(boundary)));inserted=True
        answer.append(packet)
    if not inserted or not any(p['label'].startswith('place_2:') for p in answer):raise ValueError('Incomplete nominal setdown candidates')
    return answer,dict(nominal_reference_start=boundary,nominal_start_explicit=True,source='original local_setdown_plan control boundary frozen before teacher execution')
