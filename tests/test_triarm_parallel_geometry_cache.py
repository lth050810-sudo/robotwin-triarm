import unittest
from unittest.mock import patch
import numpy as np
from mplib import Pose
from mplib.collision_detection.fcl import Box,CollisionObject,FCLObject
from envs.robot import triarm_engineering as e

class GeometryCacheTests(unittest.TestCase):
    def objects(self):return {s:FCLObject(s,Pose(),[CollisionObject(Box(.1,.1,.1))],[Pose(p=[i*.2,0,0])]) for i,s in enumerate(('a','b'))}
    def test_unchanged_content_reuses_validated_geometry_not_pose(self):
        objects=self.objects()
        with patch.object(e._db,'_fcl_shape_snapshot',wraps=e._db._fcl_shape_snapshot) as snapshot:
            world=e.FclSampleWorld(objects,[('a','b')],lambda:15);count=snapshot.call_count
            before=world.check(objects,lambda:15)
            self.assertEqual(snapshot.call_count,count)
            objects['b'].shapes[0].set_pose(Pose(p=[.09,0,0]))
            after=world.check(objects,lambda:15)
            self.assertEqual(before['collisions'],[]);self.assertEqual(after['collisions'],[('a','b')])
    def test_replacing_shape_content_still_rejects(self):
        objects=self.objects();world=e.FclSampleWorld(objects,[('a','b')],lambda:15)
        objects['b']=FCLObject('b',Pose(),[CollisionObject(Box(.2,.1,.1))],[Pose()])
        with self.assertRaises(ValueError):world.check(objects,lambda:15)
    def test_convex_vertices_and_topology_both_invalidate_cache(self):
        from mplib.collision_detection.fcl import Convex
        vertices=np.array([[0,0,0],[.1,0,0],[0,.1,0],[0,0,.1]],dtype=float)
        faces=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]],dtype=np.int32)
        for change in ('vertices','topology'):
            objects=self.objects();objects['a']=FCLObject('a',Pose(),[CollisionObject(Convex(vertices,faces))],[Pose()])
            world=e.FclSampleWorld(objects,[('a','b')],lambda:15);world.check(objects,lambda:15)
            v=vertices.copy();f=faces.copy()
            if change=='vertices':v[1,0]=.101
            else:f[0]=np.roll(f[0],1)
            objects['a']=FCLObject('a',Pose(),[CollisionObject(Convex(v,f))],[Pose()])
            with self.subTest(change=change),self.assertRaises(ValueError):world.check(objects,lambda:15)

if __name__=='__main__':unittest.main(verbosity=2)
