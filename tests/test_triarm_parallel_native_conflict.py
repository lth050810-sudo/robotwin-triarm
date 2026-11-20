"""Real native geometry crossing fixture, using unchanged sampled checker."""
import unittest
import numpy as np
from mplib import Pose
from mplib.collision_detection.fcl import Box,CollisionObject,FCLObject
from envs.robot.triarm_parallel import choose_schedule
from envs.robot.triarm_engineering import FclSampleWorld,check_prepared_samples

class NativeConflictTests(unittest.TestCase):
    def test_crossing_rejects_simultaneous_and_accepts_bounded_wait(self):
        controls={s+'_arm':dict(status='Success',position=np.linspace(-.2,.2,401)[:,None],velocity=np.ones((401,1))*.25) for s in ('left','right','third')}
        starts={s:np.array([-.2]) for s in ('left','right','third')};results=[]
        def probe(control,timeout):
            n=max(len(x['position']) for x in control.values())
            path=np.array([[control[s+'_arm']['position'][min(i,len(control[s+'_arm']['position'])-1),0] for s in ('left','right','third')] for i in range(n)])
            def prepare(remaining):
                objects={s:FCLObject(s,Pose(),[CollisionObject(Box(.02,.02,.02))],[Pose()]) for s in ('left','right','third')}
                pairs=[('left','right'),('left','third'),('right','third')]
                world=FclSampleWorld(objects,pairs,remaining)
                def query(q,remaining):
                    for side,pose in zip(('left','right','third'),([q[0],0,0],[0,q[1],0],[.8,q[2],0])):
                        objects[side]=FCLObject(side,Pose(),[CollisionObject(Box(.02,.02,.02))],[Pose(p=pose)])
                    return world.check(objects,remaining)
                return dict(path=path,pairs=pairs,collision_query=query,motion_coefficients={p:np.ones(3) for p in pairs},snapshot_version=1,expected_version=1)
            result=check_prepared_samples(prepare,timeout_s=timeout);results.append(result);return result
        chosen,evidence=choose_schedule(controls,starts,probe)
        self.assertEqual(results[0]['reason'],'COLLISION');self.assertTrue(results[-1]['accepted'])
        self.assertEqual(evidence['delays'],{'left':62})
        self.assertLess(evidence['delays']['left'],len(controls['left_arm']['position']))
        self.assertFalse(results[-1]['certified'])

if __name__=='__main__':unittest.main(verbosity=2)
