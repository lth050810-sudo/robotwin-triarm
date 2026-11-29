"""Behavioral boundaries for policy calibration; native scenes are tested separately."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace as S
import numpy as np
from envs.task_support.stack_blocks_triarm.policy_contact import PolicyContactController
from scripts.panda_learning import model_reason
import test_triarm_contact_controller as native_fixture


class ProtocolCalibrationTests(unittest.TestCase):
    def controller(self, gap, geometry=True):
        c=PolicyContactController.__new__(PolicyContactController)
        c.pending=None; c.release_adjustment=None; c._failed_release=None
        e=dict(entity=object(),side='left',arm='arm_0',index=0,joints=[])
        c.entries={'a':e}; c._entries=lambda _: [e]
        c._support=lambda *_: S(height=0.,kind='placement')
        c._check_support=lambda *_: None
        c._corners=lambda _: np.array([[0.,0.,gap]])
        c.release_geometry=lambda _: geometry
        c._validate_release_control=lambda *_: None
        robot=S(left_gripper_scale=[0.,.04],get_gripper_target=lambda _: .5,
                get_left_ee_pose=lambda:[0,0,1,1,0,0,0])
        c.task=S(robot=robot,_sim_step=10,_sim_time=.04,scene=S(get_timestep=lambda:.004),
                 take_action_cnt=0,step_lim=256,safety_abort=False,eval_success=False,last_action_result=None)
        c.book=S(record=lambda _:S(state='HELD'),_records={},_tokens={},generation=1,failure=None)
        c.foundation=None;c.middle=None;c.stack_registered=False;c.top_registered=False
        c.closed=False;c._policy_scope=None;c._policy_control=None;c.sequence=0
        c.episode_generation='e';c.audit=[];c.info=lambda:{}
        return c

    def packet(self):
        return dict(protocol='policy_contact_v2',embodiment='franka_panda_triarm',
                    arm_joint_dims=[7,7,7],episode_generation='e',sequence=0,
                    kind='contact',duration_steps=100,
                    requests=[dict(arm='arm_0',object='block_0',op='begin_release',support='table')])

    def test_release_accepts_calibrated_vertical_window(self):
        for gap in [-.001,0.,.00032,.00059,.001081,.002]:
            with self.subTest(gap=gap):
                c=self.controller(gap)
                self.assertEqual(c.prepare_contact(self.packet())['kind'],'release')

    def test_release_still_rejects_outside_window_and_bad_relation(self):
        for gap,geometry in [(-.001001,True),(.002001,True),(float('nan'),True),(.001,False)]:
            with self.subTest(gap=gap,geometry=geometry),self.assertRaises(ValueError):
                self.controller(gap,geometry).prepare_contact(self.packet())

    def test_rejection_does_not_arm_precision_lock_for_next_move(self):
        c=self.controller(.0025)
        self.assertFalse(c.apply_packet(self.packet()))
        self.assertEqual(c.task._sim_step,10)
        self.assertIsNone(c.release_adjustment)
        # A regular correction has legitimate XY/rotation and companion motion.
        action=[.01,.02,.99,1.,.01,0.,0.,.5]*3
        c._prepare_release_move(dict(action_type='ee',action=action))
        c._prepare_release_move(dict(action_type='qpos',action=[.1]*24))

    def test_public_release_reason_is_numeric_free_for_all_gaps(self):
        for gap in ['0.00032','0.001081','0.0025','-0.002','nan','invalid']:
            with self.subTest(gap=gap):
                self.assertEqual(set(model_reason('Release needs client approach: gap_m='+gap)),{'code'})

    def test_reason_classification_preserves_pre_calibration_contract(self):
        # These bounds classify public feedback; the physical release window
        # is tested separately. Redaction must not change the public category.
        cases={'0.0003':'request_rejected','0.000300001':'release_approach_required',
               '0.001081':'release_approach_required','0.0025':'release_approach_required',
               '0.003':'release_approach_required','0.003000001':'request_rejected',
               '0.007309277905151235':'request_rejected','-0.002':'request_rejected',
               'nan':'request_rejected','invalid':'request_rejected'}
        for gap,code in cases.items():
            with self.subTest(gap=gap):
                self.assertEqual(model_reason('Release needs client approach: gap_m='+gap),{'code':code})

    def test_profile_and_loader_accept_point_two_but_not_more(self):
        f=native_fixture.ControllerTests();f.setUp()
        try:
            from envs.robot.triarm_contact import ContactController
            profile=json.loads(json.dumps(f.profile));profile['support_speed_m_s']=.2
            c=ContactController(f.task,profile)
            self.assertEqual(c.profile['support_speed_m_s'],.2)
            for speed in [.200001,float('nan'),0.]:
                profile['support_speed_m_s']=speed
                with self.subTest(speed=speed),self.assertRaises(ValueError):ContactController(f.task,profile)
            path=Path(__file__).resolve().parents[1]/'env_cfg/stack_blocks_triarm_contact.json'
            self.assertEqual(json.loads(path.read_text())['support_speed_m_s'],.2)
        finally:f.doCleanups()

    def test_existing_factory_geometry_covers_two_mm_without_changing_xy_or_support(self):
        from test_stack_blocks_triarm_verified_contact import TestFactoryContact
        f=TestFactoryContact();f.setUp()
        c,blue,red,green,actors,records,points=f.fixture()
        for i,actor,support,height in [(0,blue,c.task.table,.74),(1,red,blue,.79),(2,green,red,.84)]:
            original=actor.matrix.copy();actor.matrix[2,3]=height+.025+.002
            e=dict(index=i,actor=actor,support=S(kind='placement',surface=support))
            self.assertTrue(c.release_geometry(e))
            actor.matrix[0,3]=1.;self.assertFalse(c.release_geometry(e))
            actor.matrix[:]=original
            e['support'].surface=object();self.assertFalse(c.release_geometry(e))


if __name__=='__main__':unittest.main()
