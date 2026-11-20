"""Native geometry reuse must never reuse stale poses, scope or acceptance."""
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch
from mplib import Pose
from mplib.collision_detection.fcl import Box, CollisionObject, FCLObject
from envs.robot import triarm_execution as ex


def box(name, x, size=.1):
    return FCLObject(name, Pose(), [CollisionObject(Box(size,size,size))], [Pose(p=[x,0,0])])


class RuntimeGeometry(TestCase):
    def setUp(self):
        self.task=SimpleNamespace(scene=object())
        self.objects={'a':box('a',0),'b':box('b',.104)}
        self.pairs=[('a','b')]
        self.live=patch.object(ex,'_live_objects',side_effect=lambda *a:(self.objects,{}))
        self.scope=patch.object(ex,'_scene_scope',side_effect=lambda *a:self.pairs)
        self.live.start();self.scope.start();self.addCleanup(self.live.stop);self.addCleanup(self.scope.stop)

    def test_warm_query_revalidates_content_without_rebuilding_bounds(self):
        self.assertTrue(ex.check_current(self.task)['accepted'])
        original=ex.engineering._db._fcl_shape_snapshot
        with patch.object(ex.engineering._db,'_fcl_shape_snapshot',wraps=original) as read:
            answer=ex.check_current(self.task)
        self.assertTrue(answer['accepted']);self.assertEqual(answer['warnings'],self.pairs)
        self.assertEqual(read.call_count,0)

    def test_pose_change_and_new_scope_detect_real_collisions(self):
        self.assertTrue(ex.check_current(self.task)['accepted'])
        self.objects['b']=box('b',.09)
        self.assertEqual(ex.check_current(self.task)['reason'],'COLLISION')
        self.objects['b']=box('b',.2);self.objects['c']=box('c',.09)
        self.pairs.append(('a','c'))
        answer=ex.check_current(self.task)
        self.assertFalse(answer['accepted']);self.assertEqual(answer['pair_count'],2)
        self.assertIn(('a','c'),answer['collision'])

    def test_changed_geometry_is_not_hidden_by_pose_cache(self):
        self.assertTrue(ex.check_current(self.task)['accepted'])
        self.objects['b']=box('b',.104,size=.2)
        answer=ex.check_current(self.task)
        self.assertFalse(answer['accepted'])
        self.assertIsNone(self.task._runtime_collision_geometry)

    def test_same_pose_still_rechecks_native_collision_each_sample(self):
        from mplib.collision_detection import fcl
        self.objects['b']=box('b',.09)
        self.assertEqual(ex.check_current(self.task)['reason'],'COLLISION')
        self.task._runtime_collision_geometry[2].max_native_queries=1
        with patch.object(fcl,'collide',wraps=fcl.collide) as collision:
            for _ in range(2):
                self.assertEqual(ex.check_current(self.task)['reason'],'COLLISION')
        self.assertEqual(collision.call_count,2)

    def test_scene_replacement_does_not_retain_previous_snapshot(self):
        self.assertTrue(ex.check_current(self.task)['accepted'])
        self.task.scene=object();self.objects['b']=box('b',.2,size=.11)
        self.assertTrue(ex.check_current(self.task)['accepted'])

    def test_late_warm_result_still_rejects(self):
        self.assertTrue(ex.check_current(self.task)['accepted'])
        now=[0.]
        original=ex.engineering.FclSampleWorld.check
        def late(probe,*args):
            result=original(probe,*args);now[0]=.100001;return result
        with patch.object(ex.time,'monotonic',side_effect=lambda:now[0]),patch.object(ex.engineering.FclSampleWorld,'check',late):
            answer=ex.check_current(self.task)
        self.assertFalse(answer['accepted']);self.assertEqual(answer['reason'],'WORLD_UNVERIFIED')
        self.assertIsNone(self.task._runtime_collision_geometry)

if __name__=='__main__':main()
