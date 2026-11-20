import unittest,importlib,copy,gzip,json,tempfile
from pathlib import Path
import numpy as np


class ContinuousQualityTests(unittest.TestCase):
    def quality(self):return importlib.import_module('stack_top_motion_quality')
    def continuity(self):return importlib.import_module('stack_continuous_motion_quality')

    def events(self):
        events=[dict(event='top_cartesian_plan',phase='top_transfer',index=i,step=100+i*50,frames=50) for i in range(4)]
        controls=[dict(phase='top_transfer',start_step=e['step'],end_step=e['step']+50,
            control={'third_arm':{'position':[[0.]*7]*50}}) for e in events]
        return events,controls

    def test_distinct_events_must_match_actual_executed_intervals(self):
        e,c=self.events();self.quality().validate_transfer_events(e,c)
        for bad in ([e[0],e[0],e[2],e[3]],list(reversed(e)),e+[dict(e[-1],step=301,index=5)]):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                self.quality().validate_transfer_events(bad,c)
        c[2]['end_step']+=1
        with self.assertRaises(ValueError):self.quality().validate_transfer_events(e,c)

    def test_executed_transport_controls_must_remain_ordered(self):
        e,c=self.events()
        with self.assertRaises(ValueError):self.quality().validate_transfer_events(e,list(reversed(c)))

    def test_historical_route_requires_explicit_complete_shape(self):
        _,c=self.events()
        c=[dict(c[0],start_step=100+i*50,end_step=150+i*50,
                phase='top_transfer' if i<5 else 'top_staging') for i in range(6)]
        self.quality().validate_transfer_events([],c,historical=True)
        with self.assertRaises(ValueError):self.quality().validate_transfer_events([],c)
        for bad in (c[:-1],c[1:],c+[c[-1]],list(reversed(c)),
                    c[:2]+[dict(c[2],start_step=201,end_step=251)]+c[3:]):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                self.quality().validate_transfer_events([],bad,historical=True)

    def complete_evidence(self):
        events=[];controls=[]
        for index,(phase,start,frames,a,b) in enumerate((
                ('top_transfer',0,50,[0,0,.87],[0,0,.90]),
                ('top_transfer',50,1000,[0,0,.90],[0,-.3,.90]),
                ('top_staging',1050,50,[0,-.3,.90],[0,-.3,.885]))):
            events.append(dict(event='top_cartesian_plan',phase=phase,index=index,step=start,
                frames=frames,start_pose=a+[1,0,0,0],target_pose=b+[1,0,0,0],
                continuous_waypoints=4 if index==1 else 0))
            controls.append(dict(phase=phase,start_step=start,end_step=start+frames,
                control={'third_arm':{'position':[[0.]*7]*frames}}))
        for start,frames in ((1100,31),(1131,251)):
            controls.append(dict(phase='place_2',start_step=start,end_step=start+frames,
                control={'third_arm':{'position':[[0.]*7]*frames}}))
        events.append(dict(event='local_setdown_plan',arm='arm_2',feedback=False,step=1131,frames=251))
        result=dict(passed=True,full_task_passed=True,contact_events=events,
                    stages=[dict(label='top_staging',step=1100)])
        trace=[]
        for i in range(1383):
            if i<50:z=.87+.03*i/50
            elif i<1050:z=.9
            elif i<1100:z=.9-.015*(i-1050)/50
            elif i<1131:z=.885-.001*(i-1100)/31
            else:z=.884-.015*(i-1131)/251
            m=np.eye(4);m[1,3]=-.3*min(1,max(0,(i-50)/1000));m[2,3]=z
            trace.append(dict(step=i,poses=[m.tolist()]*3))
        return result,dict(controls=controls),trace

    def assert_corruption_rejected(self,kind):
        result,commands,trace=self.complete_evidence()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            def save():
                (root/'result.json').write_text(json.dumps(result))
                for name,obj in (('commands',commands),('physical_trace',trace)):
                    with gzip.open(root/(name+'.json.gz'),'wt') as f:json.dump(obj,f)
            save();self.assertTrue(self.continuity().evaluate(root)['passed'])
            if kind=='missing_lift':result['contact_events'].pop(0)
            else:
                extra=copy.deepcopy(commands['controls'][0]);extra['start_step']+=1;extra['end_step']+=1
                commands['controls'].append(extra)
            save()
            with self.assertRaises(ValueError):self.continuity().evaluate(root)

    def test_full_acceptance_rejects_missing_lift_event(self):
        self.assert_corruption_rejected('missing_lift')

    def test_full_acceptance_rejects_extra_overlapping_control(self):
        self.assert_corruption_rejected('extra_control')

    def rows(self,pause=False):
        rows=[]
        for i in range(1001):
            u=i/1000
            if pause:u=(min(i,450)+max(0,i-550))/900
            m=np.eye(4);m[1,3]=-.3*u;m[2,3]=.9
            rows.append(dict(step=i,poses=[m.tolist()]*3))
        return rows

    def test_continuous_actual_motion_has_no_interior_pause(self):
        r=self.continuity().continuity_metrics(self.rows(),0,1000)
        self.assertTrue(r['passed']);self.assertEqual(r['max_interior_pause_s'],0.)
        self.assertGreater(min(r['waypoint_min_speed_m_s']),.005)

    def test_actual_stop_cannot_hide_behind_correct_endpoints(self):
        r=self.continuity().continuity_metrics(self.rows(True),0,1000)
        self.assertFalse(r['passed']);self.assertGreater(r['max_interior_pause_s'],.08)

    def test_vertical_motion_cannot_hide_horizontal_stop(self):
        rows=self.rows(True)
        for i,row in enumerate(rows):
            row['poses'][2][2][3]+=.0008*np.sin(i*.15)
        result=self.continuity().continuity_metrics(rows,0,1000)
        self.assertFalse(result['passed'])
        self.assertGreater(result['max_interior_pause_s'],.08)

    def test_lateral_motion_cannot_hide_forward_stop(self):
        rows=self.rows(True)
        for i,row in enumerate(rows):
            row['poses'][2][0][3]=.0008*np.sin(i*.15)
        rows[-1]['poses'][2][0][3]=0.
        result=self.continuity().continuity_metrics(rows,0,1000)
        self.assertFalse(result['passed'])
        self.assertGreater(result['max_interior_pause_s'],.08)

    def test_backward_travel_is_not_forward_progress(self):
        rows=self.rows()
        for i,row in enumerate(rows):
            if 450<=i<=550:u=.45-.0005*(i-450)
            elif i>550:u=.40+.60*(i-550)/450
            else:u=i/1000
            row['poses'][2][1][3]=-.3*u
        result=self.continuity().continuity_metrics(rows,0,1000)
        self.assertFalse(result['passed'])
        self.assertGreater(result['max_interior_pause_s'],.08)

    def test_missing_or_nonfinite_actual_positions_rejected(self):
        for mode in ('missing','nan'):
            rows=self.rows()
            if mode=='missing':rows.pop(500)
            else:rows[500]['poses'][2][1][3]=float('nan')
            with self.subTest(mode=mode),self.assertRaises(ValueError):
                self.continuity().continuity_metrics(rows,0,1000)


if __name__=='__main__':unittest.main()
