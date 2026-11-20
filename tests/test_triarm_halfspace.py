"""Analytic halfspace fixtures, independent of native distance estimates."""
import importlib.util
import itertools
from pathlib import Path
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('halfspace_distance',ROOT/'envs/robot/triarm_distance.py')
db=importlib.util.module_from_spec(spec);spec.loader.exec_module(db)

def box():return np.array(list(itertools.product((-.05,.05),repeat=3)))

class HalfspaceBounds(unittest.TestCase):
    def call(self,z=.056,n=(0,0,1),d=0,plane=None,**kwargs):
        t=np.eye(4);t[2,3]=z
        return db.vertices_halfspace_lower_bound(box(),t,n,d,np.eye(4) if plane is None else plane,**kwargs)

    def test_native_safe_ground_clearance(self):
        from mplib import Pose
        from mplib.collision_detection.fcl import Box,Halfspace,CollisionObject,FCLObject
        a=FCLObject('box',Pose(),[CollisionObject(Box(.1,.1,.1))],[Pose(p=[0,0,.056])])
        b=FCLObject('ground',Pose(),[CollisionObject(Halfspace([0,0,1],0))],[Pose()])
        for first,second in ((a,b),(b,a)):
            r=db.fcl_object_lower_bound(first,second)
            self.assertTrue(r['clearance_certified'],r)
            self.assertAlmostEqual(r['lower_bound_m'],.006)
            self.assertFalse(r['execution_authorized'])

    def test_above_and_below_margin(self):
        for z,safe in ((.056,True),(.054,False),(.05,False),(-.1,False)):
            r=self.call(z);self.assertEqual(r['clearance_certified'],safe)
            self.assertLessEqual(r['lower_bound_m'],max(z-.05,0)+1e-17)

    def test_offset_and_translated_plane(self):
        t=np.eye(4);t[2,3]=.25
        r=self.call(z=.356,d=.05,plane=t)
        self.assertTrue(r['clearance_certified']);self.assertAlmostEqual(r['lower_bound_m'],.006)

    def test_reversed_normal_changes_solid_side(self):
        self.assertFalse(self.call(n=(0,0,-1))['clearance_certified'])
        r=self.call(z=-.056,n=(0,0,-1));self.assertTrue(r['clearance_certified'])

    def test_affine_inverse_transpose_not_rotation_assumption(self):
        t=np.eye(4);t[2,2]=2
        r=self.call(z=.156,d=.05,plane=t)
        self.assertTrue(r['clearance_certified']);self.assertAlmostEqual(r['lower_bound_m'],.006)
        t[:3,:3]=[[0,0,2],[0,1,0],[-1,0,0]]
        r=db.vertices_halfspace_lower_bound([[.106,0,0]],np.eye(4),[0,0,1],.05,t)
        self.assertTrue(r['clearance_certified']);self.assertAlmostEqual(r['lower_bound_m'],.006)

    def test_oblique_plane_exact_support(self):
        r=db.vertices_halfspace_lower_bound([[.125,.125,0]],np.eye(4),[1,1,0],0,np.eye(4))
        self.assertGreater(r['lower_bound_m'],.1767);self.assertLessEqual(r['lower_bound_m'],.25/np.sqrt(2))

    def test_shear_and_negative_scale_preserve_solid_orientation(self):
        t=np.eye(4);t[2,0]=1
        r=db.vertices_halfspace_lower_bound([[0,0,.125]],np.eye(4),[0,0,1],0,t)
        self.assertAlmostEqual(r['lower_bound_m'],.125/np.sqrt(2))
        self.assertLessEqual(r['lower_bound_m'],.125/np.sqrt(2))
        t=np.eye(4);t[2,2]=-1
        self.assertFalse(self.call(plane=t)['clearance_certified'])
        self.assertTrue(self.call(z=-.056,plane=t)['clearance_certified'])

    def test_large_common_translation_preserves_small_gap(self):
        t=np.eye(4);t[2,3]=1e14
        for gap in (.004,.006):
            r=db.vertices_halfspace_lower_bound([[0,0,gap]],t,[0,0,1],0,t)
            self.assertEqual(r['lower_bound_m'],gap)
            self.assertEqual(r['clearance_certified'],gap>=.005)

    def test_normal_magnitude_is_not_clearance(self):
        r=self.call(n=(0,0,1024),d=2.048)
        self.assertFalse(r['clearance_certified']);self.assertAlmostEqual(r['lower_bound_m'],.004)

    def test_threshold_no_upward_rounding(self):
        args=([[0,0,.125]],np.eye(4),[0,0,1],0,np.eye(4))
        self.assertTrue(db.vertices_halfspace_lower_bound(*args,clearance_m=.125)['clearance_certified'])
        self.assertFalse(db.vertices_halfspace_lower_bound(*args,clearance_m=np.nextafter(.125,np.inf))['clearance_certified'])

    def test_cache_never_reuses_plane_or_pose_safety(self):
        cache=db.ExactGeometryCache()
        self.assertTrue(self.call(cache=cache)['clearance_certified'])
        self.assertFalse(self.call(d=.002,cache=cache)['clearance_certified'])
        self.assertFalse(self.call(z=.054,cache=cache)['clearance_certified'])
        self.assertFalse(self.call(n=(0,0,-1),cache=cache)['clearance_certified'])

    def test_certificate_replay_and_tampering(self):
        t=np.eye(4);t[2,3]=.056
        args=(box(),t,[0,0,1],0,np.eye(4));r=db.vertices_halfspace_lower_bound(*args)
        self.assertTrue(db.verify_halfspace_certificate(*args,r))
        for changes in ({'lower_bound_m':1.},{'execution_authorized':True},{'clearance_m':.004},{'clearance_certified':False}):
            self.assertFalse(db.verify_halfspace_certificate(*args,dict(r,**changes)))
        self.assertFalse(db.verify_halfspace_certificate(box(),t,[0,0,1],.002,np.eye(4),r))

    def test_invalid_geometry_and_limits_fail_closed(self):
        for changes in ({'n':(0,0,0)},{'n':(0,0,float('nan'))},{'d':float('inf')},
                        {'plane':np.zeros((4,4))},{'timeout_s':0},{'clearance_m':.004},{'max_vertices':2}):
            with self.subTest(changes=changes):self.assertEqual(self.call(**changes)['reason'],'WORLD_UNVERIFIED')
        t=np.eye(4);t[0,0]=0
        self.assertEqual(self.call(plane=t)['reason'],'WORLD_UNVERIFIED')

    def test_expiration_discards_cached_results(self):
        ticks=iter([0.,0.,10.]);r=self.call(timeout_s=1,clock=lambda:next(ticks,10.))
        self.assertEqual(r['reason'],'BUDGET_EXHAUSTED');self.assertFalse(r['clearance_certified'])

    def test_compound_later_ground_cannot_be_skipped(self):
        from mplib import Pose
        from mplib.collision_detection.fcl import Box,Halfspace,CollisionObject,FCLObject
        a=FCLObject('box',Pose(),[CollisionObject(Box(.1,.1,.1))],[Pose()])
        b=FCLObject('ground',Pose(),[CollisionObject(Box(.1,.1,.1)),CollisionObject(Halfspace([0,0,1],0))],
                    [Pose(p=[1,0,0]),Pose()])
        r=db.fcl_object_lower_bound(a,b)
        self.assertEqual(r['checked_shape_pairs'],2);self.assertFalse(r['clearance_certified'])

    def test_halfspace_pair_unsupported_fails_closed(self):
        from mplib import Pose
        from mplib.collision_detection.fcl import Halfspace,CollisionObject,FCLObject
        a=FCLObject('ground',Pose(),[CollisionObject(Halfspace([0,0,1],0))],[Pose()])
        self.assertEqual(db.fcl_object_lower_bound(a,a)['reason'],'WORLD_UNVERIFIED')

if __name__=='__main__':unittest.main()
