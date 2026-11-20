"""Physical continuity acceptance; fixed limits, independent of task success."""
from pathlib import Path
import argparse,gzip,json
import numpy as np
from stack_top_motion_quality import evaluate as positional_quality,segment_metrics


def continuity_metrics(trace,start,end):
    segment_metrics(trace,start,end)  # Require contiguous, complete physical frames.
    rows=[r for r in trace if start<=r['step']<=end]
    positions=np.asarray([[r['poses'][2][i][3] for i in range(3)] for r in rows],dtype=float)
    if not np.isfinite(positions).all():raise ValueError('Nonfinite physical position')
    delta=positions[-1,:2]-positions[0,:2]
    if np.linalg.norm(delta)<.01:raise ValueError('No measurable horizontal transfer')
    progress=(positions[:,:2]-positions[0,:2])@delta/np.dot(delta,delta)
    # Signed progress along the measured XY route: vertical/lateral jitter
    # and backwards travel cannot count as forward transport.
    speed=np.gradient(positions[:,:2],.004,axis=0)@delta/np.linalg.norm(delta)
    interior=(progress>=.1)&(progress<=.9)
    if not interior.any():raise ValueError('Missing interior motion evidence')
    longest=run=0
    for active,slow in zip(interior,speed<=.003):
        run=run+1 if active and slow else 0;longest=max(longest,run)
    minima=[]
    for fraction in (.25,.5,.75):
        matches=np.flatnonzero(progress>=fraction)
        if not len(matches):raise ValueError('Missing waypoint crossing')
        index=int(matches[0])
        if index<25 or index+25>=len(speed):raise ValueError('Incomplete waypoint speed window')
        minima.append(float(speed[index-25:index+26].min()))
    pause=longest*.004
    return dict(passed=pause<=.08 and min(minima)>=.005,
        max_interior_pause_s=pause,waypoint_min_speed_m_s=minima,
        pause_speed_threshold_m_s=.003,pause_limit_s=.08,waypoint_minimum_m_s=.005,
        waypoint_half_window_s=.1,start=start,end=end,duration_s=(end-start)*.004)


def evaluate(directory):
    directory=Path(directory);base=positional_quality(directory)
    with gzip.open(directory/'physical_trace.json.gz','rt') as f:trace=json.load(f)
    with gzip.open(directory/'commands.json.gz','rt') as f:commands=json.load(f)
    result=json.loads((directory/'result.json').read_text())
    intervals=base['horizontal']
    for left,right in zip(intervals,intervals[1:]):
        if left['end']!=right['start']:raise ValueError('Gap between horizontal controls')
    continuity=continuity_metrics(trace,intervals[0]['start'],intervals[-1]['end'])
    nominal=[e for e in result['contact_events'] if e.get('event')=='local_setdown_plan'
             and e.get('arm')=='arm_2' and e.get('feedback') is False]
    if len(nominal)!=1:raise ValueError('Missing nominal third setdown')
    controls=[c for c in commands['controls'] if c['start_step']==nominal[0]['step'] and c['phase']=='place_2']
    if len(controls)!=1:raise ValueError('Missing executed nominal setdown interval')
    control=controls[0];down=segment_metrics(trace,control['start_step'],control['end_step'])
    if len(control['control']['third_arm']['position'])!=control['end_step']-control['start_step']:
        raise ValueError('Executed setdown sample count mismatch')
    duration=(control['end_step']-control['start_step'])*.004
    passed=base['passed'] and continuity['passed'] and duration<=1.5 and down['upward_reversal_m']<=.002
    return dict(passed=bool(passed),source=str(directory),position_quality=base,continuity=continuity,
        nominal_setdown=down,nominal_setdown_s=duration,nominal_setdown_limit_s=1.5)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--out',required=True)
    args=p.parse_args();result=evaluate(args.directory)
    with Path(args.out).open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2));raise SystemExit(not result['passed'])
