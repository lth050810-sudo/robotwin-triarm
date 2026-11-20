"""A final descent must use a fresh measured hand-object transform."""
import sys,unittest
from types import SimpleNamespace as NS
import numpy as np
sys.path.insert(0,'/root/robotwin-triarm/RoboTwin-src/tests')
import test_triarm_contact_controller as fixtures

class DescentTests(unittest.TestCase):
    setUp=fixtures.ControllerTests.setUp
    contact=fixtures.ControllerTests.contact
    begin=fixtures.ControllerTests.begin
    release_operation=fixtures.ControllerTests.release_operation
    def prepare(self):
        self.release_operation()
        self.goal=self.task.get_sort_target(None)
        self.queries=[]
        def resolve(actor,tag,target,**kw):
            self.queries.append((actor,tag,target,kw))
            return [float(self.target.pose.p[0]),0.,1.,1.,0.,0.,0.]
        self.task.get_place_pose=resolve
        self.assertTrue(hasattr(self.manager,'issue_descent'))
        token=self.manager.issue_descent(self.target,'arm_0',self.goal)
        return NS(action='move',arm_tag=NS(canonical='arm_0'),target_pose=[0,0,0,1,0,0,0],args={'_controlled_contact':token})
    def test_resolves_after_transport_without_mutating_original_action(self):
        action=self.prepare();self.target.pose.p=[.02,0,.8]
        result=self.manager.prepare_action(action)
        self.assertEqual(result.target_pose[0],float(self.target.pose.p[0]))
        self.assertEqual(action.target_pose[0],0.)
        self.assertAlmostEqual(self.queries[0][2][2],self.goal[2])
    def test_descent_resolution_cannot_be_replayed(self):
        action=self.prepare();self.manager.prepare_action(action)
        with self.assertRaises(ValueError):self.manager.prepare_action(action)
    def test_wrong_arm_does_not_receive_descent_authority(self):
        action=self.prepare();action.arm_tag.canonical='arm_1'
        with self.assertRaises(ValueError):self.manager.prepare_action(action)
        self.assertEqual(self.queries,[])
    def test_expired_descent_never_calls_planner(self):
        action=self.prepare();self.task._sim_step+=7501
        with self.assertRaises(ValueError):self.manager.prepare_action(action)
        self.assertEqual(self.queries,[])
    def test_descent_cannot_begin_without_fresh_resolution(self):
        action=self.prepare()
        with self.assertRaises(ValueError):self.manager.begin_action(action.args['_controlled_contact'],{})
    def test_noncontact_action_is_identity_noop(self):
        self.assertTrue(hasattr(self.manager,'prepare_action'))
        action=NS(args={});self.assertIs(self.manager.prepare_action(action),action)

if __name__=='__main__':unittest.main(verbosity=2)
