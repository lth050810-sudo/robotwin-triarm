import unittest
from types import SimpleNamespace as NS
import numpy as np
import test_tri_panda_setdown as fixture
from envs.robot.triarm_contact_motion import plan_setdown
from envs.task_support.stack_blocks_triarm.factory_contact import FactoryController


class PandaLocalReleaseTests(unittest.TestCase):
    setUp=fixture.PandaSetdownTests.setUp

    def test_each_seven_joint_arm_has_bounded_local_feedback_and_endpoint_hold(self):
        for i,side in enumerate(('left','right','third')):
            setattr(self.task.robot,side+'_arm_joints',self.task.robot.third_arm_joints)
            self.entry.update(index=i,side=side)
            with self.subTest(arm=i):
                result=plan_setdown(self.task,self.entry,self.target,feedback=True,
                    reference=[0,0,1,1,0,0,0],descent=.0005)
                self.assertEqual(result['position'].shape,(151,7))
                self.assertTrue(np.all(np.diff(result['position'][:,2])<=1e-9))
                np.testing.assert_allclose(result['position'][-1,:3],self.target[:3],atol=2e-7)
                np.testing.assert_array_equal(result['velocity'][50:],np.zeros((101,7)))
                np.testing.assert_array_equal(self.art.get_qpos(),self.q)

    def test_factory_micro_release_uses_fixed_reference_for_all_three_arms(self):
        for i,side in enumerate(('left','right','third')):
            c=object.__new__(FactoryController);calls=[];c.events=[]
            e=dict(index=i,side=side,arm='arm_'+str(i),entity=object(),support=NS(kind='placement',height=0.))
            task=NS(_sim_step=100,get_arm_pose=lambda arm:[0,0,1+len(calls)*.0001,1,0,0,0])
            setattr(task,side+'_move_to_pose',lambda *a:(_ for _ in ()).throw(AssertionError('Global micro-replan forbidden')))
            c.task=task;c.book=NS(record=lambda actor:NS(state='HELD'))
            c._check_support=lambda *a:(False,False,0.)
            c._corners=lambda entry:np.array([[0,0,[.0012,.0008,.0002][len(calls)]]])
            def plan(entry,target,**kw):
                calls.append((list(target),kw));return dict(status='Success',position=np.zeros((151,7)),velocity=np.zeros((151,7)))
            c._plan_setdown=plan
            def execute(control):task._sim_step+=len(control[side+'_arm']['position']);return True
            task.take_dense_action=execute
            with self.subTest(arm=i):
                c._settle_for_release(e)
                self.assertEqual(len(calls),2)
                np.testing.assert_allclose([x[0][2] for x in calls],[.9995,.999])
                self.assertEqual([x[1]['descent'] for x in calls],[.0005,.001])
                self.assertEqual(task._sim_step,402)

if __name__=='__main__':unittest.main()
