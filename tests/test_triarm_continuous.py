"""Analytic behavioral controls for continuous, not merely sampled, clearance."""
import importlib.util
import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(os.environ.get('ROBOTWIN_TEST_SOURCE_ROOT',Path(__file__).resolve().parents[1]))
spec=importlib.util.spec_from_file_location('continuous',ROOT/'envs/robot/triarm_continuous.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)

class TestContinuous(unittest.TestCase):
    @staticmethod
    def prepared(query):
        return dict(path=[[0.],[.1]],pairs=[('a','b')],distance_query=query,
            motion_coefficients={('a','b'):[1.]},snapshot_version=1,expected_version=1)

    def test_preparation_and_validation_share_one_deadline(self):
        now=[0.]
        def query(*args):now[0]=1.2;return 10.
        def prepare(remaining):
            self.assertEqual(remaining(),1.);now[0]=.8
            self.assertAlmostEqual(remaining(),.2);return self.prepared(query)
        r=c.certify_prepared_polyline(prepare,timeout_s=1.,clock=lambda:now[0])
        self.assertFalse(r['certified']);self.assertEqual(r['reason'],'BUDGET_EXHAUSTED')

    def test_late_preparation_cannot_start_geometry_queries(self):
        now=[0.];calls=[]
        def prepare(remaining):now[0]=2.;return self.prepared(lambda *args:calls.append(args) or 10.)
        r=c.certify_prepared_polyline(prepare,timeout_s=1.,clock=lambda:now[0])
        self.assertFalse(r['certified']);self.assertEqual(calls,[])

    def test_total_elapsed_includes_preparation(self):
        now=[0.]
        def query(*args):now[0]=.4;return 10.
        def prepare(remaining):now[0]=.3;return self.prepared(query)
        r=c.certify_prepared_polyline(prepare,timeout_s=1.,clock=lambda:now[0])
        self.assertTrue(r['certified']);self.assertAlmostEqual(r['elapsed_s'],.4)

    def test_invalid_entry_budget_does_not_run_preparation(self):
        calls=[]
        def prepare(remaining):calls.append(True);return self.prepared(lambda *args:10.)
        r=c.certify_prepared_polyline(prepare,timeout_s=16.)
        self.assertFalse(r['certified']);self.assertEqual(calls,[])

    def test_repeated_intervals_reuse_exact_path_work(self):
        # Real work-count contract: adding pairs must not redo an identical
        # interval's interpolation and coordinate envelope for every pair.
        path=np.linspace(np.zeros(12),np.ones(12)*.01,51)
        def run(count):
            pairs=[('a',str(i)) for i in range(count)]
            with patch.object(c,'Fraction',wraps=c.Fraction) as fractions:
                result=c.certify_polyline(path,pairs,lambda *args:10.,{p:[1.]*12 for p in pairs},
                    snapshot_version=1,expected_version=1)
                self.assertTrue(result['certified'])
                self.assertEqual(result['evaluations'],count)
                return fractions.call_count
        single=run(1);multiple=run(20)
        self.assertLess(multiple,4*single)

    def test_path_cache_never_survives_invocation(self):
        seen=[]
        def query(pair,q,remaining):seen.append(q.copy());return 10.
        self.assertTrue(self.check([[0.],[.2]],query,[1.])['certified'])
        self.assertTrue(self.check([[.4],[.6]],query,[1.])['certified'])
        self.assertEqual(float(seen[0][0]),.1)
        self.assertEqual(float(seen[1][0]),.5)

    def test_tiny_nonzero_motion_is_not_rounded_to_static(self):
        r=self.check([[0.],[1e-20]],lambda *args:.006,[1e20],max_depth=1)
        self.assertFalse(r['certified']);self.assertEqual(r['reason'],'SUBDIVISION_EXHAUSTED')

    def test_reused_interval_still_checks_deadline(self):
        now=[0.];calls=[]
        def query(pair,q,remaining):
            calls.append(pair)
            if len(calls)==2:now[0]=2.
            return 10.
        pairs=[('a','b'),('a','c')]
        r=c.certify_polyline([[0.],[.1]],pairs,query,{p:[1.] for p in pairs},
            snapshot_version=1,expected_version=1,timeout_s=1.,clock=lambda:now[0])
        self.assertFalse(r['certified']);self.assertEqual(r['reason'],'BUDGET_EXHAUSTED')

    def test_chain_radius_includes_offsets_and_prismatic_extension(self):
        chain=[dict(kind='prismatic',index=1,parent=[.2,0,0],child=[.1,0,0],extent=.4),
               dict(kind='revolute',index=0,parent=[0,0,0],child=[.3,0,0])]
        bound=c.chain_motion_coefficients(chain,.5,3)
        self.assertGreaterEqual(bound[0],1.5)
        self.assertLess(bound[0],1.5000000001)
        self.assertEqual(bound[1],1.);self.assertEqual(bound[2],0.)

    def test_unknown_joint_and_unbounded_prismatic_rejected(self):
        for chain in ([dict(kind='ball',index=0,parent=[0,0,0],child=[0,0,0])],
                      [dict(kind='prismatic',index=0,parent=[0,0,0],child=[0,0,0],extent=float('inf'))]):
            with self.assertRaises(ValueError):c.chain_motion_coefficients(chain,.5,1)

    def test_rotation_bound_encloses_analytic_point_motion(self):
        # Elbow 1 m offset, tip 2 m from elbow; root movement <=3*dq.
        chain=[dict(kind='revolute',index=1,parent=[1.,0,0],child=[0,0,0]),
               dict(kind='revolute',index=0,parent=[0,0,0],child=[0,0,0])]
        coeff=c.chain_motion_coefficients(chain,2.,2)
        self.assertEqual(list(coeff),[3.,2.])
        for delta in (.0001,.3,1.,math.pi):
            self.assertGreaterEqual(coeff[0]*delta,6*math.sin(delta/2))

    def check(self,path,query,coefficients,**kwargs):
        return c.certify_polyline(path, [('a','b')], query, {('a','b'):coefficients},
            snapshot_version='episode-1/step-4',expected_version='episode-1/step-4',**kwargs)

    def test_safe_whole_path_and_no_execution_permission(self):
        r=self.check([[0.],[.1],[.2]],lambda pair,q,remaining: .5-q[0],[1.])
        self.assertTrue(r['certified']);self.assertFalse(r['execution_authorized'])
        self.assertGreaterEqual(r['min_certified_clearance_m'],.299999999)

    def test_safe_endpoints_cannot_hide_thin_obstacle(self):
        # Two point bodies: obstacle at x=.37, endpoints and midpoint all safe.
        r=self.check([[0.],[1.]],lambda p,q,b: abs(q[0]-.37),[1.])
        self.assertFalse(r['certified']);self.assertGreater(r['evaluations'],1)
        self.assertIsNotNone(r['unverified_interval'])

    def test_actual_start_connection_is_not_skipped(self):
        # Raw -1 -> model +1 crosses obstacle; planned path +1 -> +2 is safe.
        r=self.check([[-1.],[1.],[2.]],lambda p,q,b: abs(q[0]),[1.])
        self.assertFalse(r['certified'])
        self.assertIsNotNone(r['unverified_interval'])
        self.assertLessEqual(r['unverified_interval'][0],1.)

    def test_all_segments_including_final_hold_are_checked(self):
        r=self.check([[0.,1.],[.1,1.],[.1,-1.]],lambda p,q,b: abs(q[0]-q[1]),[1.,1.])
        self.assertFalse(r['certified'])

    def test_opposing_arm_motion_uses_both_bounds(self):
        r=self.check([[-1.,1.],[1.,-1.]],lambda p,q,b: abs(q[0]-q[1]),[1.,1.])
        self.assertFalse(r['certified'])

    def test_rotating_offset_geometry_cannot_use_endpoint_translation(self):
        # radius 2 point rotates past (0,2); endpoint chord is not its sweep.
        r=self.check([[0.],[math.pi]],lambda p,q,b: math.hypot(2*math.cos(q[0]),2*math.sin(q[0])-2),[2.])
        self.assertFalse(r['certified'])

    def test_safe_curve_requires_subdivision(self):
        r=self.check([[0.],[1.]],lambda p,q,b: math.sqrt((q[0]-.5)**2+.01**2),[1.])
        self.assertTrue(r['certified']);self.assertGreater(r['evaluations'],1)

    def test_depth_and_evaluation_exhaustion_never_pass(self):
        for budget in ({'max_depth':1},{'max_evaluations':1}):
            with self.subTest(budget=budget):
                r=self.check([[0.],[1.]],lambda p,q,b: math.sqrt((q[0]-.5)**2+.01**2),[1.],**budget)
                self.assertFalse(r['certified']);self.assertIn(r['reason'],('SUBDIVISION_EXHAUSTED','BUDGET_EXHAUSTED'))

    def test_unknown_invalid_or_missing_bound_fails_closed(self):
        for coeff in ([float('nan')],[-1.],[],[float('inf')]):
            with self.subTest(coeff=coeff):
                r=self.check([[0.],[1.]],lambda p,q,b: 10.,coeff)
                self.assertFalse(r['certified']);self.assertEqual(r['reason'],'INPUT_UNVERIFIED')

    def test_bad_or_late_distance_result_fails_closed(self):
        for value in (float('nan'),float('inf'),-1.,None):
            r=self.check([[0.],[0.]],lambda p,q,b: value,[0.])
            self.assertFalse(r['certified'])
        now=[0.]
        def query(p,q,b):now[0]=2.;return 10.
        r=self.check([[0.],[0.]],query,[0.],timeout_s=1.,clock=lambda:now[0])
        self.assertFalse(r['certified']);self.assertEqual(r['reason'],'BUDGET_EXHAUSTED')

    def test_stale_snapshot_never_queries_geometry(self):
        calls=[]
        r=c.certify_polyline([[0.],[1.]],[('a','b')],lambda *a:calls.append(a),{('a','b'):[1.]},
                             snapshot_version='old',expected_version='new')
        self.assertFalse(r['certified']);self.assertEqual(calls,[])
        self.assertEqual(r['reason'],'STALE_SNAPSHOT')

    def test_all_pairs_and_no_five_mm_reduction(self):
        r=c.certify_polyline([[0.],[0.]],[('a','b'),('a','c')],lambda pair,q,b: .004 if pair[1]=='c' else 1.,
            {('a','b'):[0.],('a','c'):[0.]},snapshot_version=1,expected_version=1)
        self.assertFalse(r['certified']);self.assertEqual(r['pair'],['a','c'])
        r=self.check([[0.],[0.]],lambda p,q,b:.004,[0.],clearance_m=.003)
        self.assertFalse(r['certified']);self.assertEqual(r['reason'],'INPUT_UNVERIFIED')

    def test_input_is_copied_and_readonly_to_query(self):
        path=np.array([[0.],[.1]])
        def query(p,q,b):
            self.assertFalse(q.flags.writeable);return 1.
        r=self.check(path,query,[1.]);self.assertTrue(r['certified'])
        np.testing.assert_array_equal(path,[[0.],[.1]])

    def test_malformed_empty_and_duplicate_pair_scope_rejected(self):
        for path,pairs in (([],[('a','b')]),([[0.]],[]),([[0.],[float('nan')]],[('a','b')]),([[0.],[1.]],[('a','b'),('a','b')])):
            r=c.certify_polyline(path,pairs,lambda *a:1.,{('a','b'):[1.]},snapshot_version=1,expected_version=1)
            self.assertFalse(r['certified']);self.assertEqual(r['reason'],'INPUT_UNVERIFIED')

if __name__=='__main__':unittest.main()
