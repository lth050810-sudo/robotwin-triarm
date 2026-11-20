"""Independent analytic fixtures for conservative geometric separation."""
import importlib.util
import itertools
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('distance_module',ROOT/'envs/robot/triarm_distance.py')
db=importlib.util.module_from_spec(spec);spec.loader.exec_module(db)

def box(center=(0,0,0),half=.05):
    return np.array(list(itertools.product((-half,half),repeat=3)))+center

class DistanceBounds(unittest.TestCase):
    def call(self,a,b,**kwargs):return db.vertices_lower_bound(a,np.eye(4),b,np.eye(4),**kwargs)

    def test_repeated_geometry_reuses_exact_support_work(self):
        cache=db.ExactGeometryCache()
        a,b=box(),box((.106,0,0))
        with patch.object(db,'Fraction',wraps=db.Fraction) as fractions:
            first=self.call(a,b,cache=cache);initial=fractions.call_count
            second=self.call(a,b,cache=cache);repeated=fractions.call_count-initial
        self.assertTrue(first['clearance_certified']);self.assertTrue(second['clearance_certified'])
        self.assertEqual(first['certificate'],second['certificate'])
        self.assertLess(repeated,initial/2)
        self.assertTrue(db.verify_vertices_certificate(a,np.eye(4),b,np.eye(4),second))

    def test_changed_vertices_and_pose_cannot_reuse_safe_result(self):
        cache=db.ExactGeometryCache();a,b=box(),box((.106,0,0))
        self.assertTrue(self.call(a,b,cache=cache)['clearance_certified'])
        b[:,0]-=.002
        self.assertFalse(self.call(a,b,cache=cache)['clearance_certified'])
        t=np.eye(4);t[0,3]=-.002
        self.assertFalse(db.vertices_lower_bound(a,np.eye(4),box((.106,0,0)),t,cache=cache)['clearance_certified'])

    def test_direction_and_threshold_are_not_cached_as_safety_flags(self):
        cache=db.ExactGeometryCache();a,b=box(),box((.106,0,0))
        self.assertTrue(self.call(a,b,cache=cache)['clearance_certified'])
        self.assertFalse(self.call(a,b,cache=cache,clearance_m=.01)['clearance_certified'])
        with patch.object(db,'_candidate_directions',return_value=[np.array([0.,1.,0.])]):
            r=self.call(a,b,cache=cache)
        self.assertFalse(r['clearance_certified']);self.assertEqual(r['lower_bound_m'],0.)

    def test_cached_support_still_checks_deadline(self):
        cache=db.ExactGeometryCache();a,b=box(),box((.106,0,0))
        self.assertTrue(self.call(a,b,cache=cache)['clearance_certified'])
        ticks=iter([0.,0.,10.,10.,10.])
        r=self.call(a,b,cache=cache,timeout_s=1.,clock=lambda:next(ticks,10.))
        self.assertFalse(r['clearance_certified']);self.assertEqual(r['reason'],'BUDGET_EXHAUSTED')

    def test_small_cache_eviction_never_changes_certificate(self):
        cache=db.ExactGeometryCache(max_entries=1,max_cached_vertices=8)
        for shift in (.106,.004,.2,.106):
            a,b=box(),box((shift,0,0))
            baseline=self.call(a,b);cached=self.call(a,b,cache=cache)
            self.assertEqual(cached['certificate'],baseline['certificate'])
            self.assertEqual(cached['clearance_certified'],baseline['clearance_certified'])

    def test_below_five_mm_cannot_be_certified(self):
        r=self.call(box(),box((.104,0,0)))
        self.assertFalse(r['clearance_certified']);self.assertLessEqual(r['lower_bound_m'],.004+1e-16)

    def test_safe_gap_has_replayable_nonexecuting_certificate(self):
        a,b=box(),box((.106,0,0));r=self.call(a,b)
        self.assertTrue(r['clearance_certified']);self.assertGreaterEqual(r['lower_bound_m'],.005)
        self.assertLessEqual(r['lower_bound_m'],.006+1e-16)
        self.assertTrue(db.verify_vertices_certificate(a,np.eye(4),b,np.eye(4),r))
        self.assertFalse(r['execution_authorized'])

    def test_overlapping_solids_never_pass(self):
        r=self.call(box(),box((.09,0,0)));self.assertFalse(r['clearance_certified'])
        self.assertEqual(r['lower_bound_m'],0.)

    def test_bad_direction_cannot_create_clearance(self):
        with patch.object(db,'_candidate_directions',return_value=[np.array([1000.,23.,-88.])]):
            r=self.call(box(),box((.104,0,0)))
        self.assertFalse(r['clearance_certified'])
        self.assertLessEqual(r['lower_bound_m'],.004+1e-16)

    def test_no_usable_direction_is_unverified(self):
        with patch.object(db,'_candidate_directions',return_value=[np.zeros(3)]):
            r=self.call(box(),box((1,0,0)))
        self.assertFalse(r['clearance_certified']);self.assertEqual(r['reason'],'DISTANCE_UNVERIFIED')

    def test_optimizer_failure_can_use_independently_valid_axis(self):
        with patch.object(db,'_optimized_direction',side_effect=RuntimeError('solver failed')):
            r=self.call(box(),box((.106,0,0)))
        self.assertTrue(r['clearance_certified'])

    def test_rotated_translated_geometry_stays_conservative(self):
        t=np.eye(4);t[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]];t[:3,3]=[100,-200,300]
        r=db.vertices_lower_bound(box(),t,box((.106,0,0)),t)
        self.assertTrue(r['clearance_certified']);self.assertLessEqual(r['lower_bound_m'],.006+1e-16)

    def test_large_translation_cancellation_does_not_invent_gap(self):
        t=np.eye(4);t[0,3]=1e14
        r=db.vertices_lower_bound(box(),t,box((.104,0,0)),t)
        self.assertFalse(r['clearance_certified']);self.assertLessEqual(r['lower_bound_m'],.004+1e-16)

    def test_exact_input_threshold_does_not_round_up(self):
        # Binary-exact point distance, clearance one float step above it.
        gap=.125; margin=np.nextafter(gap,np.inf)
        r=self.call([[0.,0.,0.]],[[gap,0.,0.]],clearance_m=margin)
        self.assertFalse(r['clearance_certified']);self.assertLessEqual(r['lower_bound_m'],gap)

    def test_exact_threshold_can_pass(self):
        r=self.call([[0,0,0]],[[.125,0,0]],clearance_m=.125)
        self.assertTrue(r['clearance_certified'])

    def test_certificate_tamper_and_geometry_change_reject(self):
        a,b=box(),box((.106,0,0));r=self.call(a,b)
        bad=dict(r,lower_bound_m=100.)
        self.assertFalse(db.verify_vertices_certificate(a,np.eye(4),b,np.eye(4),bad))
        self.assertFalse(db.verify_vertices_certificate(a,np.eye(4),b-.02,np.eye(4),r))

    def test_certificate_cannot_forge_clearance_or_execution_flags(self):
        a,b=box(),box((.104,0,0));r=self.call(a,b)
        for changed in (dict(r,clearance_certified=True),dict(r,execution_authorized=True),
                        dict(r,clearance_m=.001)):
            with self.subTest(changed=changed):
                self.assertFalse(db.verify_vertices_certificate(a,np.eye(4),b,np.eye(4),changed))

    def test_random_axis_boxes_bounded_by_analytic_distance(self):
        rng=np.random.default_rng(42027)
        for center in rng.uniform(-.25,.25,(40,3)):
            analytic=float(np.linalg.norm(np.maximum(np.abs(center)-.1,0.)))
            r=self.call(box(),box(center))
            self.assertLessEqual(r['lower_bound_m'],analytic+1e-14)
            if analytic<.005:self.assertFalse(r['clearance_certified'])

    def test_malformed_and_nonfinite_geometry_fail_closed(self):
        for a in ([],[[float('nan'),0,0]],[[float('inf'),0,0]],[[0,0]],'bad'):
            with self.subTest(a=a):self.assertFalse(self.call(a,box())['clearance_certified'])

    def test_invalid_transform_and_resource_options_fail_closed(self):
        t=np.eye(4);t[3,0]=1
        self.assertFalse(db.vertices_lower_bound(box(),t,box((1,0,0)),np.eye(4))['clearance_certified'])
        for opts in ({'timeout_s':0},{'timeout_s':float('inf')},{'max_vertices':2},{'clearance_m':.004}):
            with self.subTest(opts=opts):self.assertFalse(self.call(box(),box((1,0,0)),**opts)['clearance_certified'])

    def test_expired_result_is_never_accepted(self):
        ticks=iter([0.,0.,10.,10.,10.,10.,10.])
        r=self.call(box(),box((1,0,0)),timeout_s=1.,clock=lambda:next(ticks,10.))
        self.assertFalse(r['clearance_certified']);self.assertEqual(r['reason'],'BUDGET_EXHAUSTED')

    def test_expiry_during_final_result_accounting_is_rejected(self):
        ticks=iter([0.]*6+[10.]*10)
        r=self.call(box(),box((1,0,0)),timeout_s=1.,clock=lambda:next(ticks,10.))
        self.assertFalse(r['clearance_certified']);self.assertEqual(r['reason'],'BUDGET_EXHAUSTED')

    def test_inputs_remain_unchanged(self):
        a,b=box(),box((.106,0,0));aa,bb=a.copy(),b.copy();self.call(a,b)
        np.testing.assert_array_equal(a,aa);np.testing.assert_array_equal(b,bb)

class NativeGeometry(unittest.TestCase):
    @staticmethod
    def object(geometries,positions):
        from mplib import Pose
        from mplib.collision_detection.fcl import CollisionObject,FCLObject
        return FCLObject('fixture',Pose(),[CollisionObject(g) for g in geometries],
                         [Pose(p=p,q=[1,0,0,0]) for p in positions])

    def test_native_box_clearance(self):
        from mplib.collision_detection.fcl import Box
        a=self.object([Box(.1,.1,.1)],[[0,0,0]])
        b=self.object([Box(.1,.1,.1)],[[.106,0,0]])
        r=db.fcl_object_lower_bound(a,b)
        self.assertTrue(r['clearance_certified']);self.assertLessEqual(r['lower_bound_m'],.006001)

    def test_cached_native_compound_still_rejects_unsupported_later_shape(self):
        from mplib.collision_detection.fcl import Box,Plane
        cache=db.ExactGeometryCache()
        a=self.object([Box(.1,.1,.1)],[[0,0,0]])
        b=self.object([Box(.1,.1,.1)],[[.106,0,0]])
        self.assertTrue(db.fcl_object_lower_bound(a,b,cache=cache)['clearance_certified'])
        bad=self.object([Box(.1,.1,.1),Plane([0,0,1],0)],[[.106,0,0],[0,0,0]])
        r=db.fcl_object_lower_bound(a,bad,cache=cache)
        self.assertFalse(r['clearance_certified']);self.assertEqual(r['reason'],'WORLD_UNVERIFIED')

    def test_compound_close_second_shape_cannot_be_skipped(self):
        from mplib.collision_detection.fcl import Box
        a=self.object([Box(.1,.1,.1)],[[0,0,0]])
        b=self.object([Box(.1,.1,.1),Box(.1,.1,.1)],[[1,0,0],[.104,0,0]])
        r=db.fcl_object_lower_bound(a,b)
        self.assertFalse(r['clearance_certified']);self.assertEqual(r['checked_shape_pairs'],2)

    def test_curved_primitives_use_enclosing_shapes(self):
        from mplib.collision_detection.fcl import Box,Cylinder,Sphere,Capsule
        for geometry in (Cylinder(.05,.1),Sphere(.05),Capsule(.05,.1)):
            with self.subTest(kind=type(geometry).__name__):
                a=self.object([geometry],[[0,0,0]]);b=self.object([Box(.1,.1,.1)],[[.106,0,0]])
                r=db.fcl_object_lower_bound(a,b)
                self.assertTrue(r['clearance_certified']);self.assertLessEqual(r['lower_bound_m'],.006001)
                self.assertIn('enclosing_box',r['shape_pairs'][0]['representations'])

    def test_unsupported_shape_does_not_disappear(self):
        from mplib.collision_detection.fcl import Box,Plane
        a=self.object([Box(.1,.1,.1)],[[0,0,0]])
        b=self.object([Box(.1,.1,.1),Plane([0,0,1],0)],[[1,0,0],[0,0,0]])
        r=db.fcl_object_lower_bound(a,b)
        self.assertFalse(r['clearance_certified']);self.assertEqual(r['reason'],'WORLD_UNVERIFIED')

    def test_native_snapshot_unchanged(self):
        from mplib.collision_detection.fcl import Box
        a=self.object([Box(.1,.1,.1)],[[0,0,0]]);b=self.object([Box(.1,.1,.1)],[[.106,0,0]])
        before=a.shapes[0].get_pose().to_transformation_matrix().copy()
        db.fcl_object_lower_bound(a,b)
        np.testing.assert_array_equal(a.shapes[0].get_pose().to_transformation_matrix(),before)

if __name__=='__main__':unittest.main()
