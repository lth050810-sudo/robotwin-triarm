"""Read-only motion-quality checks on physical traces, separate from task success."""
from pathlib import Path
import argparse,gzip,json,math


def segment_metrics(trace, start, end):
    if type(start) is not int or type(end) is not int or end<=start:
        raise ValueError('Invalid motion evidence interval')
    rows=[r for r in trace if start<=r['step']<=end]
    if [r['step'] for r in rows]!=list(range(start,end+1)):
        raise ValueError('Missing or duplicate physical motion evidence')
    z=[float(r['poses'][2][2][3]) for r in rows]
    if not all(math.isfinite(v) for v in z):raise ValueError('Nonfinite physical motion evidence')
    low=z[0];rise=0.
    for value in z:
        low=min(low,value);rise=max(rise,value-low)
    return dict(start=start,end=end,z_span_m=max(z)-min(z),upward_reversal_m=rise,
                start_z_m=z[0],end_z_m=z[-1],frames=len(z))


def validate_transfer_events(events, controls, *, historical=False):
    phases=('top_transfer','top_staging')
    relevant=[c for c in controls if c['phase'] in phases]
    if type(historical) is not bool:
        raise ValueError('Invalid historical evidence mode')
    if historical:
        if events or [c['phase'] for c in relevant]!=['top_transfer']*5+['top_staging']:
            raise ValueError('Incomplete historical five-leg transfer and staging')
    elif not events or len(events)!=len(relevant):
        raise ValueError('Missing or extra Cartesian transport control/event')
    previous_end=-1
    for c in relevant:
        start=c['start_step'];end=c['end_step'];control=c['control']
        if (type(start) is not int or type(end) is not int or end<=start
                or start<previous_end or (historical and previous_end>=0 and start!=previous_end)):
            raise ValueError('Overlapping, unordered or incomplete transport controls')
        if (control.get('third_arm') is None or len(control['third_arm']['position'])!=end-start
                or any(v is not None for k,v in control.items() if k!='third_arm')):
            raise ValueError('Transport control does not match actual third-arm samples')
        previous_end=end
    if historical:return
    previous_end=-1;previous_index=-1
    for e,c in zip(events,relevant):
        start=e['step'];frames=e['frames'];index=e['index'];end=start+frames
        if (type(start) is not int or type(frames) is not int or frames<=0
                or type(index) is not int or index<=previous_index or start<previous_end
                or e['phase'] not in phases):
            raise ValueError('Duplicate or unordered Cartesian transfer events')
        if (c['start_step'],c['end_step'],c['phase'])!=(start,end,e['phase']):
            raise ValueError('Cartesian event does not match an executed control interval')
        previous_end=end;previous_index=index


def evaluate(directory):
    directory=Path(directory)
    result=json.loads((directory/'result.json').read_text())
    with gzip.open(directory/'physical_trace.json.gz','rt') as f:trace=json.load(f)
    events=result['contact_events'];stages={r['label']:r['step'] for r in result['stages']}
    horizontal=[];horizontal_events=[]
    with gzip.open(directory/'commands.json.gz','rt') as f:commands=json.load(f)
    cartesian=[e for e in events if e.get('event')=='top_cartesian_plan']
    validate_transfer_events(cartesian,commands['controls'],historical=not cartesian)
    for e in events:
        if e.get('event')!='top_cartesian_plan' or e['phase']!='top_transfer':continue
        dx=e['target_pose'][0]-e['start_pose'][0];dy=e['target_pose'][1]-e['start_pose'][1]
        if math.hypot(dx,dy)>.01:
            horizontal.append(segment_metrics(trace,e['step'],e['step']+e['frames']))
            horizontal_events.append(e)
    baseline=False
    if not horizontal and (directory/'commands.json.gz').exists():
        # Old verified five-leg route: one lift followed by four lateral legs.
        controls=[c for c in commands['controls'] if c['phase']=='top_transfer']
        if len(controls)!=5:raise ValueError('Unexpected historical transfer sequence')
        horizontal=[segment_metrics(trace,c['start_step'],c['end_step']) for c in controls[1:]]
        baseline=True
    continuous=(len(horizontal_events)==1 and type(horizontal_events[0].get('continuous_waypoints')) is int
                and 2<=horizontal_events[0]['continuous_waypoints']<=4)
    if len(horizontal)!=4 and not continuous:raise ValueError('Incomplete horizontal transfer evidence')
    nominal=[e for e in events if e.get('event')=='local_setdown_plan'
             and e.get('arm')=='arm_2' and e.get('feedback') is False]
    if len(nominal)!=1:raise ValueError('Missing third nominal setdown')
    approach=segment_metrics(trace,stages['top_staging'],nominal[0]['step'])
    max_span=max(r['z_span_m'] for r in horizontal)
    passed=bool(result.get('passed') and result.get('full_task_passed')
                and max_span<=.002 and approach['upward_reversal_m']<=.002)
    return dict(passed=passed,source=str(directory),historical_baseline=baseline,
                physical_task_passed=bool(result.get('passed') and result.get('full_task_passed')),
                horizontal=horizontal,approach=approach,max_horizontal_z_span_m=max_span,
                horizontal_span_limit_m=.002,approach_reversal_limit_m=.002)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory');parser.add_argument('--out',required=True)
    args=parser.parse_args();result=evaluate(args.directory)
    with Path(args.out).open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2));raise SystemExit(not result['passed'])
