"""Engineering acceptance is sampled collision rejection, not a 5 mm proof."""
import importlib.util
import itertools
from fractions import Fraction
from pathlib import Path
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('engineering',ROOT/'envs/robot/triarm_engineering.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
PAIR=('a','b')

class Samples(unittest.TestCase):
    def run_path(self,path,query=None,coeff=None,**opts):
        if query is None:query=lambda q,remaining:dict(collisions=[],warnings=[PAIR],checked_pairs=1)
        if coeff is None:coeff=np.ones(len(path[0]))
        def prepare(remaining):
            return dict(path=path,pairs=[PAIR],collision_query=query,motion_coefficients={PAIR:coeff},
                        snapshot_version=1,expected_version=1)
        return e.check_prepared_samples(prepare,**opts)

    def test_warning_does_not_fail_or_claim_continuous_proof(self):
        r=self.run_path([[0.],[.01]])
        self.assertTrue(r['accepted']);self.assertFalse(r['certified']);self.assertFalse(r['execution_authorized'])
        self.assertEqual(r['mode'],'engineering');self.assertEqual(len(r['warnings']),1)

    def test_actual_collision_rejects(self):
        r=self.run_path([[0.],[.01]],lambda q,r:dict(collisions=[PAIR],warnings=[],checked_pairs=1))
        self.assertFalse(r['accepted']);self.assertEqual(r['reason'],'COLLISION')

    def test_initial_bridge_and_every_waypoint_and_interpolation_checked(self):
        seen=[]
        def query(q,r):seen.append(q.copy());return dict(collisions=[],warnings=[],checked_pairs=1)
        r=self.run_path([[0.],[.02],[.003]],query)
        self.assertTrue(r['accepted'])
        self.assertEqual(float(seen[0][0]),0.);self.assertEqual(float(seen[-1][0]),.003)
        self.assertIn(.02,[float(q[0]) for q in seen]);self.assertGreater(len(seen),3)
        self.assertLessEqual(max(abs(b[0]-a[0]) for a,b in zip(seen,seen[1:])),.005000000000001)

    def test_intermediate_collision_not_hidden_by_safe_endpoints(self):
        def query(q,r):return dict(collisions=[PAIR] if .007<q[0]<.013 else [],warnings=[],checked_pairs=1)
        r=self.run_path([[0.],[.02]],query)
        self.assertFalse(r['accepted']);self.assertEqual(r['reason'],'COLLISION')

    def test_two_and_three_arm_dimensions_and_inputs_unchanged(self):
        for dimension in (14,21,46):
            path=np.array([np.zeros(dimension),np.ones(dimension)*.0001]);before=path.copy()
            r=self.run_path(path);self.assertTrue(r['accepted']);np.testing.assert_array_equal(path,before)

    def test_late_query_and_preparation_reject(self):
        now=[0.]
        def query(q,r):now[0]=2.;return dict(collisions=[],warnings=[],checked_pairs=1)
        self.assertEqual(self.run_path([[0.],[.01]],query,timeout_s=1,clock=lambda:now[0])['reason'],'BUDGET_EXHAUSTED')
        now[0]=0.
        def prepare(r):now[0]=2.;return {}
        self.assertEqual(e.check_prepared_samples(prepare,timeout_s=1,clock=lambda:now[0])['reason'],'BUDGET_EXHAUSTED')

    def test_invalid_or_unverified_query_never_passes(self):
        for returned in (None,{},dict(collisions=[],warnings=[],checked_pairs=0),
                         dict(collisions=[],warnings=[('x','y')],checked_pairs=1)):
            r=self.run_path([[0.],[.01]],lambda q,r:returned);self.assertFalse(r['accepted'])

    def test_stale_scope_empty_pairs_and_bad_coefficients(self):
        def prepare(r):return dict(path=[[0.],[.01]],pairs=[PAIR],collision_query=lambda *a:None,
            motion_coefficients={PAIR:[1.]},snapshot_version=1,expected_version=2)
        self.assertEqual(e.check_prepared_samples(prepare)['reason'],'STALE_SNAPSHOT')
        for coeff in ([-1.],[float('nan')],[]):self.assertFalse(self.run_path([[0.],[.01]],coeff=coeff)['accepted'])

    def test_resource_limits_and_long_segment_refuse(self):
        self.assertFalse(self.run_path([[0.],[1.]],timeout_s=16)['accepted'])
        r=self.run_path([[0.],[100.]])
        self.assertFalse(r['accepted']);self.assertEqual(r['reason'],'INTERPOLATION_LIMIT')

    def test_float_rounding_cannot_exceed_sample_travel_limit(self):
        r=self.run_path([[1e14],[np.nextafter(1e14,np.inf)]])
        self.assertFalse(r['accepted']);self.assertEqual(r['reason'],'INTERPOLATION_UNREPRESENTABLE')

class Native(unittest.TestCase):
    @staticmethod
    def obj(geometries,positions):
        from mplib import Pose
        from mplib.collision_detection.fcl import CollisionObject,FCLObject
        return FCLObject('fixture',Pose(),[CollisionObject(g) for g in geometries],[Pose(p=p) for p in positions])

    def boxes(self,shift):
        from mplib.collision_detection.fcl import Box
        return {'a':self.obj([Box(.1,.1,.1)],[[0,0,0]]),'b':self.obj([Box(.1,.1,.1)],[shift])}

    def test_four_mm_warns_but_no_collision(self):
        objects=self.boxes([.104,0,0]);probe=e.FclSampleWorld(objects,[PAIR],lambda:2.)
        r=probe.check(objects,lambda:2.)
        self.assertEqual(r['collisions'],[]);self.assertEqual(r['warnings'],[PAIR]);self.assertEqual(r['checked_pairs'],1)

    def test_same_four_mm_fixture_passes_engineering_but_not_strict(self):
        objects=self.boxes([.104,0,0])
        def prepare(remaining):
            probe=e.FclSampleWorld(objects,[PAIR],remaining)
            return dict(path=[[0.],[0.]],pairs=[PAIR],collision_query=lambda q,r:probe.check(objects,r),
                        motion_coefficients={PAIR:[0.]},snapshot_version=1,expected_version=1)
        sampled=e.check_prepared_samples(prepare)
        self.assertTrue(sampled['accepted']);self.assertFalse(sampled['certified']);self.assertTrue(sampled['warnings'])
        strict_spec=importlib.util.spec_from_file_location('strict_fixture',ROOT/'envs/robot/triarm_continuous.py')
        strict=importlib.util.module_from_spec(strict_spec);strict_spec.loader.exec_module(strict)
        proof=strict.certify_polyline([[0.],[0.]],[PAIR],
            lambda pair,q,r:e._db.fcl_object_lower_bound(objects['a'],objects['b'])['lower_bound_m'],
            {PAIR:[0.]},snapshot_version=1,expected_version=1)
        self.assertFalse(proof['certified']);self.assertEqual(proof['reason'],'CLEARANCE_UNVERIFIED')

    def test_overlap_rejected(self):
        objects=self.boxes([.09,0,0]);probe=e.FclSampleWorld(objects,[PAIR],lambda:2.)
        self.assertEqual(probe.check(objects,lambda:2.)['collisions'],[PAIR])

    def test_touching_is_not_a_safe_broadphase_skip(self):
        objects=self.boxes([.1,0,0]);probe=e.FclSampleWorld(objects,[PAIR],lambda:2.)
        r=probe.check(objects,lambda:2.);self.assertGreater(probe.native_queries,0)
        self.assertTrue(r['warnings'] or r['collisions'])

    def test_weak_x_projection_does_not_hide_y_clearance(self):
        objects=self.boxes([.1056,.4,0]);probe=e.FclSampleWorld(objects,[PAIR],lambda:2.)
        r=probe.check(objects,lambda:2.);self.assertEqual(r['collisions'],[]);self.assertEqual(r['warnings'],[])

    def test_compound_later_shape_cannot_be_skipped(self):
        from mplib.collision_detection.fcl import Box
        objects=self.boxes([1,0,0]);objects['b']=self.obj([Box(.1,.1,.1),Box(.1,.1,.1)],[[1,0,0],[.09,0,0]])
        self.assertEqual(e.FclSampleWorld(objects,[PAIR],lambda:2.).check(objects,lambda:2.)['collisions'],[PAIR])

    def test_unsupported_and_changed_geometry_reject(self):
        from mplib.collision_detection.fcl import Box,Plane
        objects=self.boxes([.2,0,0]);probe=e.FclSampleWorld(objects,[PAIR],lambda:2.)
        objects['b']=self.obj([Box(.3,.3,.3)],[[.2,0,0]])
        with self.assertRaises(ValueError):probe.check(objects,lambda:2.)
        objects['b']=self.obj([Box(.1,.1,.1),Plane([0,0,1],0)],[[.2,0,0],[0,0,0]])
        with self.assertRaises(ValueError):e.FclSampleWorld(objects,[PAIR],lambda:2.)

    def test_pose_change_cannot_reuse_safe_cache(self):
        from mplib import Pose
        objects=self.boxes([.104,0,0]);probe=e.FclSampleWorld(objects,[PAIR],lambda:2.)
        self.assertFalse(probe.check(objects,lambda:2.)['collisions'])
        objects['b'].shapes[0].set_pose(Pose(p=[.09,0,0]))
        self.assertEqual(probe.check(objects,lambda:2.)['collisions'],[PAIR])

    def test_native_primitive_change_invalidates_even_if_enclosing_box_equal(self):
        from mplib.collision_detection.fcl import Box,Capsule
        objects={'a':self.obj([Capsule(1.,.1)],[[0,0,0]]),
                 'b':self.obj([Box(.1,.1,.1)],[[.99,.99,0]])}
        probe=e.FclSampleWorld(objects,[PAIR],lambda:2.);probe.check(objects,lambda:2.)
        objects['a']=self.obj([Capsule(1.,np.nextafter(.1,np.inf))],[[0,0,0]])
        with self.assertRaises(ValueError):probe.check(objects,lambda:2.)

    def test_ground_far_warn_close_and_collide(self):
        from mplib.collision_detection.fcl import Halfspace
        for z,warning,collision in ((.2,False,False),(.054,True,False),(.04,False,True)):
            objects=self.boxes([0,0,z]);objects['a']=self.obj([Halfspace([0,0,1],0)],[[0,0,0]])
            r=e.FclSampleWorld(objects,[PAIR],lambda:2.).check(objects,lambda:2.)
            self.assertEqual(bool(r['collisions']),collision)
            if not collision:self.assertEqual(bool(r['warnings']),warning)

    def test_geometry_query_does_not_mutate_poses(self):
        objects=self.boxes([.104,0,0]);before=[o.shapes[0].get_pose().to_transformation_matrix().copy() for o in objects.values()]
        e.FclSampleWorld(objects,[PAIR],lambda:2.).check(objects,lambda:2.)
        for old,obj in zip(before,objects.values()):np.testing.assert_array_equal(old,obj.shapes[0].get_pose().to_transformation_matrix())

    def test_native_cap_and_empty_scope(self):
        objects=self.boxes([.09,0,0]);probe=e.FclSampleWorld(objects,[PAIR],lambda:2.,max_native_queries=1)
        probe.check(objects,lambda:2.)
        objects=self.boxes([.08,0,0])
        with self.assertRaises(TimeoutError):probe.check(objects,lambda:2.)
        with self.assertRaises(ValueError):e.FclSampleWorld(objects,[],lambda:2.)

    def test_outward_bounds_enclose_exact_transformed_corners(self):
        rng=np.random.default_rng(2710)
        for shift in (0.,1e14):
            t=np.eye(4);t[:3,:3]=rng.uniform(-2,2,(3,3));t[:3,3]=[shift,.2,-.3]
            lo=np.array([[-.123,-.04,-.05]]);hi=np.array([[.125,.03,.06]])
            lower,upper=e._enclosing_world_bounds(lo,hi,t[None])
            for corner in itertools.product(*zip(lo[0],hi[0])):
                for i in range(3):
                    exact=sum(Fraction(float(t[i,j]))*Fraction(float(corner[j])) for j in range(3))+Fraction(float(t[i,3]))
                    self.assertLessEqual(Fraction(float(lower[0,i])),exact)
                    self.assertGreaterEqual(Fraction(float(upper[0,i])),exact)

    def test_rotated_ground_conservative_separation(self):
        from mplib import Pose
        from mplib.collision_detection.fcl import Halfspace
        objects=self.boxes([.2,0,0]);objects['a']=self.obj([Halfspace([0,0,1],0)],[[0,0,0]])
        objects['a'].shapes[0].set_pose(Pose(q=[2**-.5,0,2**-.5,0]))
        r=e.FclSampleWorld(objects,[PAIR],lambda:2.).check(objects,lambda:2.)
        self.assertEqual(r['collisions'],[]);self.assertEqual(r['warnings'],[])

    def test_two_halfspaces_are_not_silently_supported(self):
        from mplib.collision_detection.fcl import Halfspace
        objects={'a':self.obj([Halfspace([0,0,1],0)],[[0,0,0]]),
                 'b':self.obj([Halfspace([0,0,-1],-.1)],[[0,0,0]])}
        with self.assertRaises(ValueError):e.FclSampleWorld(objects,[PAIR],lambda:2.).check(objects,lambda:2.)

if __name__=='__main__':unittest.main()
