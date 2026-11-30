"""Reject sensor-ray misregistration and artificial multi-view width gains."""
import unittest
import numpy as np
from scripts import rgbd_prefix as m
import test_rgbd_prefix as fixtures

class FusionTest(unittest.TestCase):
    def calibrated_frame(self):
        f=fixtures.VisionTest().frame()
        f.camera_to_world=np.eye(4);f.camera_to_world[2,3]=1.1
        return f

    def test_overwide_individual_view_cannot_be_dropped_before_union(self):
        a=self.calibrated_frame();b=self.calibrated_frame();b.intrinsic=b.intrinsic.copy();b.intrinsic[0,0]*=.95
        with self.assertRaises(m.PrefixError):m.locate_blocks([a,b],max_uncertainty_m=.0004,fuse_views=True)

    def test_partial_views_cannot_hide_extrinsic_bias_even_below_50mm_union(self):
        a=self.calibrated_frame();b=self.calibrated_frame()
        for x in (100,300,500):
            a.rgb[250:350,x+48:x+50]=0;b.rgb[250:350,x+48:x+50]=0
        b.extrinsic=b.extrinsic.copy();b.extrinsic[0,3]+=.001
        with self.assertRaises(m.PrefixError):m.locate_blocks([a,b],max_uncertainty_m=.0004,fuse_views=True)

    def test_actual_sensor_ray_offset_is_recovered_without_world_geometry(self):
        k=np.array([[100.,0,2],[0,100.,2],[0,0,1.]])
        v,u=np.indices((5,5));z=np.full((5,5),.3)
        p=np.stack(((u+.9375-2)*z/100,-(v+.4375-2)*z/100,-z,np.zeros_like(z)),axis=-1)
        self.assertTrue(hasattr(m,'sensor_pixel_offset'),'Native ray calibration is missing')
        np.testing.assert_allclose(m.sensor_pixel_offset(p,k),[.9375,.4375],atol=1e-12)
        p[2,2,0]+=.001
        with self.assertRaises(m.PrefixError):m.sensor_pixel_offset(p,k)

    def test_declared_sensor_offset_changes_world_centers_by_calibrated_pixel_pitch(self):
        f=fixtures.VisionTest().frame();f.pixel_offset=(1.,.5)
        centers,_=m.locate_blocks([f])
        self.assertAlmostEqual(centers[1,0],.00025,places=9)

    def test_disagreeing_extrinsics_cannot_make_an_overwide_union_confident(self):
        a=self.calibrated_frame();b=self.calibrated_frame();b.extrinsic=b.extrinsic.copy();b.extrinsic[0,3]-=.002
        # Both individual views pass; a 2 mm disagreement must not be hidden by selecting one.
        with self.assertRaises(m.PrefixError):m.locate_blocks([a,b],max_uncertainty_m=.0004,fuse_views=True)

    def test_complementary_consistent_edges_reduce_center_interval(self):
        a=self.calibrated_frame();b=self.calibrated_frame()
        # Each view loses 3 columns on a different side, while their union is complete.
        for x in (100,300,500):
            a.rgb[250:350,x-50:x-47]=0;b.rgb[250:350,x+47:x+50]=0
        with self.assertRaises(m.PrefixError):m.locate_blocks([a],max_uncertainty_m=.0004)
        centers,audit=m.locate_blocks([a,b],max_uncertainty_m=.0004,fuse_views=True)
        np.testing.assert_allclose(centers,[[-.1,0,.775],[0,0,.775],[.1,0,.775]],atol=1e-10)
        self.assertTrue(all(max(row['raw_union_span_m'][:2])<=.05 for row in audit))
        self.assertTrue(all(len(row['per_view'])==2 for row in audit))

if __name__=='__main__':unittest.main()
