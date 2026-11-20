import unittest
from types import SimpleNamespace as S
import numpy as np
from envs.task_support.stack_blocks_triarm.factory_criteria import FactorySpec

class TestTaskSuccess(unittest.TestCase):
    def fixture(self):
        from envs.task_support.stack_blocks_triarm.factory_task import FactoryProbe
        task=object.__new__(FactoryProbe);task.factory_spec=FactorySpec();task.table_z_bias=0.;task._sim_step=125
        task.factory_monitor=S(passed=True,last_step=125);task.safety_abort=False
        matrices=[];records={};task._actor_contacts_arm_gripper=lambda *args:False
        for i,name in enumerate(task.BLOCKS):
            m=np.eye(4);m[:3,3]=[0,-.08,.765+.05*i];matrices.append(m)
            entity=S(pose=S(to_transformation_matrix=lambda m=m:m));setattr(task,name,S(actor=entity))
        task._triarm_contact=S(book=S(failure=None,record=lambda actor:records.get(id(actor))))
        return task,matrices,records
    def test_fresh_observation_and_actual_geometry_required(self):
        task,m,records=self.fixture();self.assertTrue(task.check_success())
        m[2][2,3]+=.1;self.assertFalse(task.check_success())
    def test_queries_do_not_accumulate_time_or_reuse_stale_success(self):
        task,m,records=self.fixture();task.factory_monitor.passed=False
        self.assertFalse(any(task.check_success() for _ in range(100)));self.assertEqual(task._sim_step,125)
        task.factory_monitor.passed=True;task._sim_step+=1;self.assertFalse(task.check_success())
    def test_held_contact_and_latched_fault_cannot_report_success(self):
        task,m,records=self.fixture();records[id(task.block_2.actor)]=S(state='HELD')
        self.assertFalse(task.check_success());records.clear()
        task._actor_contacts_arm_gripper=lambda *args:True;self.assertFalse(task.check_success())
        task._actor_contacts_arm_gripper=lambda *args:False
        task._triarm_contact.book.failure='collision';self.assertFalse(task.check_success())

if __name__=='__main__':unittest.main()
