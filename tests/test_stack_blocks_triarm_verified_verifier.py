"""Negative verifier tests use synthetic traces, never acceptance evidence."""
import copy,unittest
from envs.task_support.stack_blocks_triarm.factory_criteria import FactorySpec
from envs.task_support.stack_blocks_triarm.verification import verify_evidence

def fixture():
    trace=[];step=0
    for phase,n in [('sync_closing',8),('sync_prelift',8),('sync_secure',3),('sync_lift',8)]:
        for j in range(n):
            step+=1
            z={'sync_closing':.765,'sync_prelift':.765+j*.001,'sync_secure':.775,'sync_lift':.775+j*.09/7}[phase]
            poses=[[[1,0,0,0],[0,1,0,0],[0,0,1,z],[0,0,0,1]] for _ in range(3)]
            keys=[s+'_gripper' for s in ('left','right','third')]
            if phase!='sync_closing':keys +=[s+'_arm' for s in ('left','right','third')]
            trace.append(dict(step=step,phase=phase,control_keys=keys,states=['HELD']*3,poses=poses,
                velocities=[[0.]*6 for _ in range(3)],jaws=[dict(qpos=[.04-j*.001]*2,targets=[.023]*2) for _ in range(3)],samples=[dict(step=step,arm='arm_'+str(i),
                    fingers=[dict(force_N=1.,depth_m=.00001)]*2,slip_m=.0001,turn_rad=.001) for i in range(3)]))
    report=dict(passed=True,physical_passed=True,finalized=True,parameters=FactorySpec().parameters(),
        stages=[dict(label='initial',step=0,poses=[[0,0,.765]]*3),dict(label='sync_lift',step=step,poses=[[0,0,.865]]*3)],
        contact_events=[dict(event=event,arm='arm_'+str(i),step=0 if event=='closing' else 8)
                        for event in ('closing','HELD') for i in range(3)],
        stop_after='lift',actual_lifts_m=[.1]*3)
    return report,trace

def full_fixture():
    report,trace=fixture();step=trace[-1]['step']
    poses=[[[1,0,0,0],[0,1,0,-.08],[0,0,1,.765+i*.05],[0,0,0,1]] for i in range(3)]
    states=['HELD']*3
    def append(phase):
        nonlocal step
        step+=1
        samples=[None if s=='FREE' else dict(step=step,arm='arm_'+str(i),fingers=[dict(force_N=1.,depth_m=0.)]*2) for i,s in enumerate(states)]
        trace.append(dict(step=step,phase=phase,states=list(states),poses=copy.deepcopy(poses),samples=samples,
                         velocities=[[0.]*6 for _ in range(3)],jaws=[dict(qpos=[.025]*2,targets=[.023]*2) for _ in range(3)]))
    def stage(name):
        report['stages'].append(dict(label=name,step=step,states=list(states),poses=[[m[0][3],m[1][3],m[2][3]] for m in poses],
                                    contacts=[[bool(j==i and states[i]=='HELD') for j in range(3)] for i in range(3)]))
    for i in range(3):
        append(f'place_{i}');states[i]='FREE';append(f'place_{i}')
        report['contact_events'].append(dict(event='FREE',arm='arm_'+str(i),step=step));stage(f'arm_{i}_released')
        append(f'withdraw_{i}');append(f'withdraw_{i}');stage(f'arm_{i}_home')
    observation=[]
    for _ in range(125):
        append('released_observation');trace[-1]['no_arm_contact']=True
        observation.append(dict(step=step,poses=copy.deepcopy(poses),free=[True]*3,no_arm_contact=True))
    shape=dict(static_friction=.3,dynamic_friction=.3,restitution=.1,contact_offset=.01,rest_offset=0.)
    report.update(stop_after='full',full_task_passed=True,actual_stack_levels=3,released_observation=observation,
        physical_parameters=dict(dt=.004,table_z=.740,goal_xy=[0,-.08],scene=dict(enable_pcm=False,enable_tgs=True),
            cubes=[dict(mass=.05,half_size=[.025]*3) for _ in range(3)],
            fingers=[[dict(mass=1.,shapes=[dict(shape)]) for _ in range(2)] for _ in range(3)]))
    return report,trace

class TestFactoryVerifier(unittest.TestCase):
    def test_full_synthetic_contract_and_stale_observation_rejected(self):
        r,t=full_fixture();self.assertTrue(verify_evidence(r,t)['final_geometry']['success'])
        for defect in ('stale_time','stale_pose','contact','missing_place','fake_home','physics','held_end','empty_samples','truncated_samples'):
            r,t=full_fixture()
            if defect=='stale_time':r['released_observation'][0]['step']+=10000
            if defect=='stale_pose':r['released_observation'][0]['poses'][0][0][3]+=.01
            if defect=='contact':t[-1]['no_arm_contact']=False
            if defect=='missing_place':t=[x for x in t if x['phase']!='place_1']
            if defect=='fake_home':next(s for s in r['stages'] if s['label']=='arm_2_home')['step']+=10000
            if defect=='physics':r['physical_parameters']['fingers'][0][0]['shapes'][0]['static_friction']=.6
            if defect=='held_end':t[-1]['states'][2]='HELD'
            if defect=='empty_samples':
                for row in t:row['samples']=[]
            if defect=='truncated_samples':t[0]['samples'].pop()
            with self.subTest(defect=defect),self.assertRaises(ValueError):verify_evidence(r,t)
    def test_good_sync_fixture(self):
        report,trace=fixture();self.assertGreater(verify_evidence(report,trace)['common_actual_closing_steps'],5)
    def test_serial_commands_false_flags_gaps_and_hold_loss_fail(self):
        for defect in ('serial','flag','gap','hold','timestamp','fake_lift','missing_sample','force','depth','slip','turn','nan'):
            report,trace=fixture()
            if defect=='serial':trace[0]['control_keys']=['left_gripper']
            if defect=='flag':report['physical_passed']=False
            if defect=='gap':trace.pop(12)
            if defect=='hold':trace[-1]['states'][1]='FREE'
            if defect=='timestamp':report['contact_events'][1]['step']=1
            if defect=='fake_lift':report['actual_lifts_m']=[.11]*3
            if defect=='missing_sample':trace[0]['samples'][0]=None
            if defect=='force':trace[0]['samples'][0]['fingers'][0]['force_N']=10.1
            if defect=='depth':trace[0]['samples'][0]['fingers'][0]['depth_m']=.0011
            if defect=='slip':trace[0]['samples'][0]['slip_m']=.0031
            if defect=='turn':trace[0]['samples'][0]['turn_rad']=.051
            if defect=='nan':trace[0]['samples'][0]['slip_m']=float('nan')
            with self.subTest(defect=defect),self.assertRaises(ValueError):verify_evidence(report,trace)

if __name__=='__main__':unittest.main()
