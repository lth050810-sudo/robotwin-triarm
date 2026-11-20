import unittest
from types import SimpleNamespace as NS
import numpy as np
from envs.task_support.stack_blocks_triarm.factory_task import FactoryProbe

class PandaGraspHoldTests(unittest.TestCase):
    def task(self):
        task=object.__new__(FactoryProbe);task.robot=NS();task.sent=[]
        for i,side in enumerate(('left','right','third')):
            joints=[NS(get_name=lambda j=j:'panda_joint'+str(j)) for j in range(1,8)]
            q=np.r_[np.arange(7)*.01+i,.04,.04]
            art=NS(get_qpos=lambda q=q:q.copy(),get_active_joints=lambda j=joints:j+[NS(get_name=lambda:'finger1'),NS(get_name=lambda:'finger2')])
            setattr(task.robot,side+'_entity',art);setattr(task.robot,side+'_arm_joints',joints)
        task.take_dense_action=lambda c:task.sent.append(c) or True
        return task
    def test_explicit_expert_hold_uses_measured_positions_and_zero_velocity(self):
        t=self.task();self.assertTrue(t.hold_grasp_positions())
        c=t.sent[0];self.assertEqual(set(c),{s+'_arm' for s in ('left','right','third')})
        for i,side in enumerate(('left','right','third')):
            np.testing.assert_array_equal(c[side+'_arm']['position'],[np.arange(7)*.01+i])
            np.testing.assert_array_equal(c[side+'_arm']['velocity'],np.zeros((1,7)))
    def test_nonfinite_feedback_rejects_before_any_command(self):
        t=self.task();t.robot.third_entity.get_qpos=lambda:np.full(9,np.nan)
        with self.assertRaises(ValueError):t.hold_grasp_positions()
        self.assertEqual(t.sent,[])
    def test_executor_rejection_is_preserved(self):
        t=self.task();t.take_dense_action=lambda c:False
        self.assertFalse(t.hold_grasp_positions())
    def test_freeze_occurs_after_all_measured_settling_and_centering(self):
        t=object.__new__(FactoryProbe);events=[]
        t.prepare_grippers=lambda:True;t.move=lambda *a:True
        for i in range(3):setattr(t,'block_'+str(i),i)
        t.grasp_actor=lambda actor,arm,**kw:(arm,[NS(),NS(),NS(action='gripper',args={'_controlled_contact':actor})])
        t._triarm_contact=NS(prepare_closing=lambda op:events.append(('ready',op)) or op)
        t.hold_grasp_positions=lambda:events.append(('freeze',None)) or True
        self.assertTrue(t.approach_all(lambda row:None))
        self.assertEqual(events,[('ready',0),('ready',1),('ready',2),('freeze',None)])

if __name__=='__main__':unittest.main()
