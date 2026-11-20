"""Measured-impact mitigation keeps closure duration and every safety limit."""
import json,sys,unittest
sys.path.insert(0,'/root/robotwin-triarm/RoboTwin-src/tests')
import numpy as np
import test_triarm_contact_controller as fixtures

SCHEDULE=dict(free_speed_m_s=.03,contact_speed_m_s=.015,switch_jaw_m=.026,frames=300)

class ClosingScheduleTests(unittest.TestCase):
    setUp=fixtures.ControllerTests.setUp
    contact=fixtures.ControllerTests.contact
    def configured(self,schedule=SCHEDULE):
        self.profile['third_closing']=dict(schedule)
        self.manager=fixtures.ContactController(self.task,self.profile)
    def close(self,index):
        side=('left','right','third')[index];target=self.actors[index]
        self.contacts=[self.contact(target,self.table,[0,0,.74],[0,0,1],[0,0,.001962])]
        operation=self.manager.issue_grasp(target,'arm_'+str(index))
        control={side+'_gripper':dict(result=[0.]*300,num_step=300,per_step=0.)}
        result=self.manager.begin_action(operation,control)[side+'_gripper']
        scale=getattr(self.task.robot,side+'_gripper_scale')
        return result,np.asarray(result['result'])*(scale[1]-scale[0])+scale[0]
    def test_three_pandas_share_original_bounded_duration_and_speed(self):
        streams=[]
        for index in range(3):
            self.setUp();result,targets=self.close(index)
            self.assertEqual(result['num_step'],300)
            self.assertAlmostEqual(targets[-1],.004,places=6)
            np.testing.assert_allclose(np.diff(targets),-.00012,atol=1e-8,rtol=0)
            streams.append(targets)
        for stream in streams[1:]:np.testing.assert_array_equal(stream,streams[0])
    def test_old_mixed_robot_schedule_rejected(self):
        with self.assertRaisesRegex(ValueError,'Retired'):self.configured()
    def test_nonfinite_schedule_rejected(self):
        schedule=dict(SCHEDULE);schedule['switch_jaw_m']=float('nan')
        with self.assertRaises(ValueError):self.configured(schedule)

if __name__=='__main__':unittest.main(verbosity=2)
