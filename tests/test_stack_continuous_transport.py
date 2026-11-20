import importlib, unittest
import numpy as np
import test_stack_top_cartesian_transport as fixtures


class ContinuousTransportTests(unittest.TestCase):
    def setUp(self):
        fixtures.TopCartesianTransportTests.setUp(self)
        self.target = [0., -.30, 1., 1., 0., 0., 0.]
        self.waypoints = [[0., -y, 1., 1., 0., 0., 0.] for y in (.075,.15,.225,.30)]

    def module(self):
        return importlib.import_module('envs.task_support.stack_blocks_triarm.top_transport')

    def plan(self, saved=None):
        return self.module().plan_top_transport(self.task,self.entry,self.target,
            recorded_plan=saved,waypoints=self.waypoints)

    def test_whole_horizontal_path_does_not_stop_at_old_waypoints(self):
        p=self.plan();q=p['position'];v=p['velocity']
        for y in (.075,.15,.225):
            i=int(np.argmin(abs(q[:,1]+y)))
            self.assertGreater(float(np.min(abs(v[i-25:i+26,1]))),.005)
        np.testing.assert_allclose(q[:,2],1.,atol=2e-7)
        self.assertTrue(np.all(np.diff(q[:,1])<=1e-8))
        np.testing.assert_array_equal(v[[0,-1]],np.zeros((2,7)))
        self.assertLessEqual(abs(v).max(),.5)
        self.assertLessEqual(abs(np.gradient(v,.004,axis=0)).max(),1.)
        np.testing.assert_array_equal(self.live,self.q)

    def test_same_saved_route_reuses_samples_without_ik(self):
        p=self.plan();calls=self.calls;replay=self.plan(p)
        np.testing.assert_array_equal(p['position'],replay['position'])
        self.assertEqual(calls,self.calls)

    def test_continuous_duration_uses_checked_speed_without_extra_stops(self):
        p=self.plan()
        self.assertLessEqual((len(p['position'])-1)*.004,6.1)
        self.assertLessEqual(abs(p['velocity']).max(),.5)
        self.assertLessEqual(abs(np.gradient(p['velocity'],.004,axis=0)).max(),1.)

    def test_continuous_route_has_bounded_cruise_speed_without_midroute_peak(self):
        p=self.plan();speed=abs(p['velocity'][:,1])
        # Synthetic native FK maps q[1] directly to horizontal metres. A broad
        # cruise section avoids the old 1.875x mid-route speed peak, without
        # increasing total travel time or stopping at guide waypoints.
        self.assertLessEqual(float(speed.max()),.065)
        middle=speed[len(speed)//3:2*len(speed)//3]
        self.assertLess(float(np.ptp(middle)),1e-5)
        self.assertGreater(float(middle.min()),.05)

    def test_branch_jump_at_waypoint_is_checked_before_reference_reset(self):
        p=self.plan();index=int(np.flatnonzero(p['position'][:,1]<=-.075)[0])
        p['position'][index,0]+=.8
        with self.assertRaisesRegex(ValueError,'branch'):
            self.plan(p)

    def test_single_segment_bound_is_not_widened(self):
        with self.assertRaises(ValueError):
            self.module().plan_top_transport(self.task,self.entry,self.target)

    def test_invalid_route_geometry_and_order_rejects(self):
        good=np.array(self.waypoints)
        for mode in ('zigzag','backwards','long_piece','wrong_end','vertical','too_many'):
            self.waypoints=good.copy()
            if mode=='zigzag':self.waypoints[1,0]=.02
            elif mode=='backwards':self.waypoints[[1,2]]=self.waypoints[[2,1]]
            elif mode=='long_piece':self.waypoints=self.waypoints[1:]
            elif mode=='wrong_end':self.waypoints[-1,1]-=.001
            elif mode=='vertical':self.waypoints[1,2]+=.01
            else:self.waypoints=np.vstack([good,good[-1]])
            with self.subTest(mode=mode),self.assertRaises(ValueError):self.plan()

    def test_continuous_route_is_not_allowed_during_staging(self):
        self.task.factory_phase='top_staging'
        with self.assertRaises(ValueError):self.plan()

    def test_only_collinear_horizontal_route_is_coalesced(self):
        start=np.array([0.,0.,1.])
        points=[np.array([0.,0.,1.03])]+[np.array([0.,-y,1.03]) for y in (.075,.15,.225,.30)]
        groups=self.module().coalesce_top_route(start,points)
        self.assertEqual([len(g) for g in groups],[1,4])
        np.testing.assert_array_equal(groups[0][0],points[0])
        np.testing.assert_array_equal(groups[1],points[1:])


if __name__=='__main__':unittest.main()
