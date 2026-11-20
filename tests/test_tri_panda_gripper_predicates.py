import unittest
from envs.robot.triarm_robot import TriArmRobot


class PandaGripperPredicateTests(unittest.TestCase):
    def test_same_measured_aperture_has_same_three_arm_categories(self):
        robot=object.__new__(TriArmRobot)
        for side,cache in [('left',0.),('right',1.),('third',.5)]:
            setattr(robot,side+'_gripper_val',cache)
        for measured in (0.,.1999,.2,.2005,.201,.45,.8,.8001,1.):
            robot.get_gripper_feedback=lambda tag,value=measured:value
            for side in ('left','right','third'):
                with self.subTest(measured=measured,side=side):
                    self.assertEqual(getattr(robot,'is_'+side+'_gripper_close')(),measured<.2)
                    self.assertEqual(getattr(robot,'is_'+side+'_gripper_open')(),measured>.8)
                    self.assertEqual(getattr(robot,'is_'+side+'_gripper_open_half')(),measured>.45)

if __name__=='__main__':unittest.main()
