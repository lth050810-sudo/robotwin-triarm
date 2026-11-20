import importlib.util
from pathlib import Path
import unittest
import numpy as np


def module_path():
    path=Path(__file__).with_name('triarm_contact_geometry.py')
    return path if path.exists() else Path(__file__).resolve().parents[1]/'envs/robot/triarm_contact_geometry.py'


class PadTests(unittest.TestCase):
    def setUp(self):
        spec=importlib.util.spec_from_file_location('pad_candidate',module_path())
        self.m=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.m)
        self.pad=dict(axis=1,surface=-.0244944,tolerance=.0015,lower=[.025,-.026,-.025],upper=[.073,-.023,.025],reaction=[0,1,0],normal_cosine=.9)
        self.point=dict(local=[.05,-.0244944,0],normal=[0,1,0],impulse=[0,.004,0],separation=0.)
    def check(self,points=None,**kw):return self.m.check_pad(points if points is not None else [self.point],self.pad,dt=kw.get('dt',.004),force_limit=10.,depth_limit=.001)
    def test_valid_inner_pad_contact(self):
        r=self.check();self.assertAlmostEqual(r['force_N'],1.);self.assertTrue(r['contact'])
    def test_backside_rejected(self):
        self.point['local'][1]=.012
        with self.assertRaises(ValueError):self.check()
    def test_tip_outside_region_rejected(self):
        self.point['local'][0]=.08
        with self.assertRaises(ValueError):self.check()
    def test_wrong_normal_rejected(self):
        self.point['normal']=[0,-1,0]
        with self.assertRaises(ValueError):self.check()
    def test_side_edge_normal_rejected(self):
        self.point['normal']=[1,0,0]
        with self.assertRaises(ValueError):self.check()
    def test_overload_rejected(self):
        self.point['impulse']=[0,.044,0]
        with self.assertRaises(ValueError):self.check()
    def test_sum_not_just_single_point_limit(self):
        self.point['impulse']=[0,.024,0]
        with self.assertRaises(ValueError):self.check([self.point,self.point])
    def test_penetration_rejected(self):
        self.point['separation']=-.0011
        with self.assertRaises(ValueError):self.check()
    def test_unloaded_penetration_still_rejected(self):
        self.point['impulse']=[0,0,0];self.point['separation']=-.002
        with self.assertRaises(ValueError):self.check()
    def test_proximity_is_not_loaded_contact(self):
        self.point.update(impulse=[0,0,0],separation=.008)
        r=self.check();self.assertFalse(r['contact']);self.assertFalse(r['loaded'])
    def test_empty_points_cannot_justify_native_collision(self):self.assertFalse(self.check([])['contact'])
    def test_invalid_impulse_fails_closed(self):
        self.point['impulse']=[0,float('nan'),0]
        with self.assertRaises(ValueError):self.check()
    def test_invalid_clock_fails_closed(self):
        for dt in (0,-.1,float('nan')):
            with self.assertRaises(ValueError):self.check(dt=dt)
    def test_normal_is_required_to_be_unit_length(self):
        self.point['normal']=[0,20,0]
        with self.assertRaises(ValueError):self.check()
    def test_contact_evidence_requires_region_even_without_load(self):
        self.point.update(impulse=[0,0,0],separation=-.0001,local=[0,.012,0])
        with self.assertRaises(ValueError):self.check()
    def mesh_pad(self):
        self.pad=dict(axis=2,surface=0,tolerance=.0015,lower=[0,0,-.002],upper=[.04,.04,.002],reaction=[0,0,-1],normal_cosine=.9,
                      triangles=[[[0,0,0],[.04,0,0],[0,.04,0]]])
        self.point.update(local=[.01,.01,0],normal=[0,0,-1],impulse=[0,0,-.004])
    def test_inner_mesh_face_is_valid(self):
        self.mesh_pad();self.assertTrue(self.check()['loaded'])
    def test_inside_bounding_box_but_outside_mesh_face_rejected(self):
        self.mesh_pad();self.point['local']=[.039,.039,0]
        with self.assertRaises(ValueError):self.check()
    def test_mesh_face_distance_limit(self):
        self.mesh_pad();self.point['local'][2]=-.0016
        with self.assertRaises(ValueError):self.check()


class CarriedGeometryTests(unittest.TestCase):
    def setUp(self):
        spec=importlib.util.spec_from_file_location('carry_candidate',module_path())
        self.m=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.m)
        from mplib import Pose
        from mplib.collision_detection import fcl
        self.Pose=Pose;self.fcl=fcl
        self.original=fcl.FCLObject('block',Pose(),[fcl.CollisionObject(fcl.Box(.04,.04,.04))],[Pose([.01,0,0],[1,0,0,0])])
    def test_new_pose_moves_collision_shapes_without_mutating_original(self):
        before=self.original.shapes[0].get_pose().to_transformation_matrix().copy()
        transform=np.eye(4);transform[0,3]=.2
        moved=self.m.moved_copy(self.original,transform)
        np.testing.assert_allclose(self.original.shapes[0].get_pose().to_transformation_matrix(),before)
        self.assertAlmostEqual(moved.shapes[0].get_pose().p[0],.21)
        self.assertEqual(moved.name,'block')
    def test_rotation_also_rotates_local_shape_offset(self):
        t=np.eye(4);t[:2,:2]=[[0,-1],[1,0]]
        moved=self.m.moved_copy(self.original,t)
        np.testing.assert_allclose(moved.shapes[0].get_pose().p,[0,.01,0],atol=1e-8)
    def test_carried_geometry_hits_obstacle_that_frozen_geometry_misses(self):
        obstacle=self.fcl.CollisionObject(self.fcl.Box(.04,.04,.04),self.Pose([.21,0,0],[1,0,0,0]))
        t=np.eye(4);t[0,3]=.2;moved=self.m.moved_copy(self.original,t)
        req=self.fcl.CollisionRequest()
        r1=self.fcl.collide(self.original.shapes[0],obstacle,req)
        r2=self.fcl.collide(moved.shapes[0],obstacle,req)
        self.assertFalse(r1.is_collision());self.assertTrue(r2.is_collision())
    def test_nonrigid_or_nonfinite_transform_rejected(self):
        for value in (2.,float('nan')):
            t=np.eye(4);t[0,0]=value
            with self.assertRaises(ValueError):self.m.moved_copy(self.original,t)


if __name__=='__main__':unittest.main(verbosity=2)
