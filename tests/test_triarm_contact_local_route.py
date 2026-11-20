"""Opaque descent routing, replay handling and narrow local-plan authority."""
import importlib.util,os,sys,unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from unittest.mock import patch
ROOT=Path('/root/robotwin-triarm/RoboTwin-src');HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests'))
p=HERE/'test_contact_bottom_descent.py'
if not p.exists():p=ROOT/'tests/test_triarm_contact_bottom_descent.py'
spec=importlib.util.spec_from_file_location('bottom_fixtures',p);fixtures=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixtures)
class LocalRouteTests(unittest.TestCase):
    setUp=fixtures.BottomDescentTests.setUp
    contact=fixtures.BottomDescentTests.contact
    prepare=fixtures.BottomDescentTests.prepare
    def ready(self):
        action=self.prepare();self.action=self.manager.prepare_action(action);self.calls=[]
        self.plan=dict(status='Success',position=np.zeros((51,2)),velocity=np.zeros((51,2)))
        def local(entry,target,feedback=False):self.calls.append((entry,target,feedback));return self.plan
        self.manager._plan_setdown=local
        return self.action
    def test_only_prepared_third_descent_uses_local_plan(self):
        action=self.ready();result=self.manager.plan_action(action)
        self.assertIs(result,self.plan);self.assertEqual(len(self.calls),1);self.assertFalse(self.calls[0][2])
    def test_unprepared_descent_cannot_plan(self):
        action=self.prepare()
        with self.assertRaises(ValueError):self.manager.plan_action(action)
    def test_replayed_local_plan_is_rejected(self):
        action=self.ready();self.manager.plan_action(action)
        with self.assertRaises(ValueError):self.manager.plan_action(action)
        self.assertEqual(len(self.calls),1)
    def test_noncontact_action_falls_through(self):
        self.ready();self.assertIsNone(self.manager.plan_action(NS(args={})))
    def test_wrong_arm_or_expired_or_changed_generation_rejected(self):
        action=self.ready();action.arm_tag=NS(canonical='arm_0')
        with self.assertRaises(ValueError):self.manager.plan_action(action)
        self.assertEqual(self.calls,[])
        self.setUp();action=self.ready();self.task._sim_step+=100000
        with self.assertRaises(ValueError):self.manager.plan_action(action)
    def test_third_descent_without_local_planning_cannot_begin(self):
        action=self.ready()
        with self.assertRaises(ValueError):self.manager.begin_action(action.args['_controlled_contact'],{'third_arm':self.plan})
    def test_successful_local_plan_enters_normal_descent_state(self):
        action=self.ready();plan=self.manager.plan_action(action)
        result=self.manager.begin_action(action.args['_controlled_contact'],{'third_arm':plan})
        self.assertIs(result['third_arm'],plan);self.assertEqual(self.manager.active_action[0],'descent')
    def test_inplace_position_edit_cannot_reuse_verified_plan_identity(self):
        action=self.ready();plan=self.manager.plan_action(action);plan['position'][0,0]=.01
        with self.assertRaises(ValueError):self.manager.begin_action(action.args['_controlled_contact'],{'third_arm':plan})
    def test_inplace_velocity_edit_cannot_reuse_verified_plan_identity(self):
        action=self.ready();plan=self.manager.plan_action(action);plan['velocity'][0,0]=.01
        with self.assertRaises(ValueError):self.manager.begin_action(action.args['_controlled_contact'],{'third_arm':plan})
    def test_status_edit_cannot_reuse_verified_plan_identity(self):
        action=self.ready();plan=self.manager.plan_action(action);plan['status']='Fail'
        with self.assertRaises(ValueError):self.manager.begin_action(action.args['_controlled_contact'],{'third_arm':plan})
    def test_inserted_update_mask_cannot_change_verified_execution(self):
        action=self.ready();plan=self.manager.plan_action(action);plan['update_mask']=np.zeros_like(plan['position'],dtype=bool)
        with self.assertRaises(ValueError):self.manager.begin_action(action.args['_controlled_contact'],{'third_arm':plan})
    def test_history_replay_uses_saved_path_without_running_ik(self):
        action=self.ready();del self.manager._plan_setdown;self.task.need_plan=False;self.task.third_move_to_pose=lambda target:self.plan
        seen=[]
        def verify(task,entry,target,**kw):seen.append(kw['recorded_plan']);return self.plan
        with patch.dict(sys.modules,{'envs.robot.triarm_contact_motion':NS(plan_setdown=verify)}):
            result=self.manager._plan_setdown(self.entry,action.target_pose,feedback=True)
        self.assertIs(result,self.plan);self.assertEqual(seen,[self.plan])

if __name__=='__main__':unittest.main(verbosity=2)
