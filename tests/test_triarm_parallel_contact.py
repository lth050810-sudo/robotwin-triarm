import copy,unittest
import numpy as np
from tests import test_triarm_contact_controller as fixtures
from envs.robot.triarm_parallel_contact import ParallelContactController

class ParallelContactTests(unittest.TestCase):
    contact=fixtures.ControllerTests.contact
    def setUp(self):
        fixtures.ControllerTests.setUp(self)
        self.manager=ParallelContactController(self.task,self.profile)
        self.entries=list(self.manager.entries.values())
        for actor in self.actors[1:]:self.contacts.append(self.contact(actor,self.table,[0,0,.74],[0,0,1],[0,0,.001962]))
    def start(self):
        ops=[self.manager.issue_grasp(e['entity'],e['arm']) for e in self.entries]
        controls={e['side']+'_gripper':dict(result=[0.]*300,num_step=300,per_step=0.) for e in self.entries}
        return ops,controls
    def test_group_closing_independent_records_same_time(self):
        ops,controls=self.start();result=self.manager.begin_group(ops,controls)
        self.assertEqual(len(self.manager.active_entries()),3)
        self.manager.validate_controls(result,False)
        self.assertEqual({x['step'] for x in self.manager.events if x['event']=='closing'},{0})
        for e in self.entries:self.assertEqual(e['joints'][0][0].limit,1)
    def test_policy_cannot_borrow_group_authority(self):
        ops,controls=self.start();result=self.manager.begin_group(ops,controls)
        with self.assertRaises(ValueError):self.manager.validate_controls(result,True)
    def test_group_execution_permission_is_consumed_once(self):
        ops,controls=self.start();result=self.manager.begin_group(ops,controls)
        self.manager.validate_controls(result,False)
        with self.assertRaises(ValueError):self.manager.validate_controls(result,False)
    def test_missing_or_extra_stream_rejected_without_consuming_valid_permit(self):
        ops,controls=self.start();result=self.manager.begin_group(ops,controls)
        partial=dict(result);partial.pop('third_gripper')
        with self.assertRaises(ValueError):self.manager.validate_controls(partial,False)
        with self.assertRaises(ValueError):self.manager.validate_controls(dict(result,third_arm={'position':[[0]*6]}),False)
        self.manager.validate_controls(result,False)
    def test_duplicate_operation_and_mixed_motion_rejected(self):
        ops,controls=self.start()
        with self.assertRaises(ValueError):self.manager.begin_group([ops[0],ops[0]],controls)
        self.assertEqual(self.manager.active_entries(),[])
        controls['left_arm']={'position':[[0,0]],'velocity':[[0,0]]}
        with self.assertRaises(ValueError):self.manager.begin_group(ops,controls)
        self.assertEqual(self.manager.active_entries(),[])
    def test_mid_initialization_fault_invalidates_all_records(self):
        ops,controls=self.start();self.contacts=self.contacts[:1]
        with self.assertRaises(ValueError):self.manager.begin_group(ops,controls)
        self.assertIsNotNone(self.manager.book.failure)
        self.assertEqual(self.manager.operations,{})
    def test_gripper_stream_mutation_cannot_borrow_authority(self):
        ops,controls=self.start();result=self.manager.begin_group(ops,controls)
        altered=copy.deepcopy(result);altered['third_gripper']['result'][0]=0
        with self.assertRaises(ValueError):self.manager.validate_controls(altered,False)
    def test_failed_execution_faults_all_and_replay_denied(self):
        ops,controls=self.start();self.manager.begin_group(ops,controls);self.manager.finish_group(False)
        self.assertIsNotNone(self.manager.book.failure)
        with self.assertRaises(ValueError):self.manager.begin_group(ops,controls)
    def test_close_without_loaded_bilateral_success_rejected(self):
        ops,controls=self.start();self.manager.begin_group(ops,controls)
        with self.assertRaises(ValueError):self.manager.finish_group(True)
        self.assertIsNotNone(self.manager.book.failure)

if __name__=='__main__':unittest.main(verbosity=2)
