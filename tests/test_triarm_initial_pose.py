import copy
import importlib.util
import os
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PRODUCTION=Path(os.environ.get('ROBOTWIN_TEST_DEPENDENCY_ROOT',str(ROOT)))
sys.path[:0]=[str(ROOT/'tests'),str(PRODUCTION/'tests'),str(PRODUCTION)]
import test_robot_config as config_fixture

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

class ConfigInitialPose(unittest.TestCase):
    def setUp(self):
        self.fx=config_fixture.RobotConfigTest();self.fx.setUp();self.addCleanup(self.fx.doCleanups)
        self.fx.loader=load('initial_config_subject',ROOT/'scripts/robot_config.py')

    def test_override_isolated_and_home_matches(self):
        config=copy.deepcopy(self.fx.tri);q=config_fixture.HOME.copy();q[0]=.1
        config['robots'][2]['initial_arm_qpos']=q.copy();before=copy.deepcopy(config)
        args,_=self.fx.resolve(config);third=args['third_embodiment_config']
        self.assertEqual(third.get('initial_arm_qpos'),q)
        self.assertEqual(third.get('homestate',[None])[0],q)
        self.assertEqual(args['left_embodiment_config']['initial_arm_qpos'],config_fixture.HOME)
        third['initial_arm_qpos'][0]=99
        self.assertEqual(config,before)
        fresh,_=self.fx.resolve(self.fx.tri)
        self.assertEqual(fresh['third_embodiment_config']['initial_arm_qpos'],config_fixture.HOME)

    def test_non_six_joint_layout(self):
        config=copy.deepcopy(self.fx.tri)
        config['robots'][2]['initial_arm_qpos']=config_fixture.HOME.copy()
        args,_=self.fx.resolve(config)
        self.assertEqual(args['third_embodiment_config'].get('initial_arm_qpos'),config_fixture.HOME)

    def test_invalid_values_rejected(self):
        for q in (None,[],[0]*5,[0]*7,[False]*6,['0']*6,[float('nan')]*6,[float('inf')]*6):
            config=copy.deepcopy(self.fx.tri);config['robots'][2]['initial_arm_qpos']=q
            with self.subTest(q=q),self.assertRaises(ValueError):self.fx.resolve(config)

    def test_main_body_override_not_silently_ignored(self):
        config=copy.deepcopy(self.fx.tri);config['robots'][0]['initial_arm_qpos']=[0]*12
        with self.assertRaises(ValueError):self.fx.resolve(config)

    def test_legacy_dual_and_tri_absence_unchanged(self):
        args,_=self.fx.resolve(self.fx.tri)
        self.assertEqual(args['third_embodiment_config']['initial_arm_qpos'],config_fixture.HOME)
        self.assertEqual(args['third_embodiment_config']['homestate'],[config_fixture.HOME]*2)
        dual,_=self.fx.resolve({'embodiment':['piper','franka',.6]})
        self.assertEqual(dual['joint_action_dim'],15)
        self.assertNotIn('third_embodiment_config',dual)


class Joint:
    def __init__(self,name):self.name=name;self.target=0.;self.velocity=0.;self.limits=np.array([[-1.,1.]])
    def get_name(self):return self.name
    def get_limits(self):return self.limits
    def set_drive_target(self,q):self.target=float(q)
    def set_drive_velocity_target(self,q):self.velocity=float(q)

class Body:
    def __init__(self):
        self.joints=[Joint('finger'),Joint('b'),Joint('a')];self.q=np.array([.03,0.,0.]);self.writes=0
    def get_active_joints(self):return self.joints
    def get_qpos(self):return self.q.copy()
    def set_qpos(self,q):self.q=np.array(q);self.writes+=1

class RuntimeInitialPose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.module=load('envs.robot.initial_pose_subject',ROOT/'envs/robot/triarm_robot.py')
    def robot(self):
        r=object.__new__(self.module.TriArmRobot);r.third_entity=Body()
        r.third_arm_joints_name=['a','b'];r.third_homestate=[.1,-.1];r._third_initial_pose_applied=False
        return r
    def test_initial_qpos_and_targets_use_names_preserving_fingers(self):
        r=self.robot();r._initialize_third_arm_pose([.1,-.1])
        np.testing.assert_array_equal(r.third_entity.q,[.03,-.1,.1])
        self.assertEqual([j.target for j in r.third_entity.joints],[0.,-.1,.1])
        self.assertTrue(r._third_initial_pose_applied)
    def test_invalid_state_never_partially_writes(self):
        for q in ([.1,2.],[float('nan'),0.],[.1],['.1',0.],[True,0.]):
            r=self.robot()
            with self.subTest(q=q),self.assertRaises(ValueError):r._initialize_third_arm_pose(q)
            self.assertEqual(r.third_entity.writes,0)
            self.assertEqual([j.target for j in r.third_entity.joints],[0.,0.,0.])
    def test_missing_and_duplicate_joint_mapping_rejected(self):
        for names in (['missing','b'],['a','a']):
            r=self.robot();r.third_arm_joints_name=names
            with self.assertRaises(ValueError):r._initialize_third_arm_pose([.1,-.1])
            self.assertEqual(r.third_entity.writes,0)
    def test_reinitializing_existing_body_is_refused(self):
        r=self.robot();r._initialize_third_arm_pose([.1,-.1])
        with self.assertRaises(RuntimeError):r._initialize_third_arm_pose([.1,-.1])
        self.assertEqual(r.third_entity.writes,1)
    def test_home_target_mismatch_rejected(self):
        r=self.robot();r.third_homestate=[0.,0.]
        with self.assertRaises(ValueError):r._initialize_third_arm_pose([.1,-.1])
        self.assertEqual(r.third_entity.writes,0)

if __name__=='__main__':unittest.main()
