import importlib
import unittest
from types import SimpleNamespace


class ControllerTests(unittest.TestCase):
    def cls(self):
        try:return importlib.import_module('envs.task_support.stack_blocks_triarm.policy_contact').PolicyContactController
        except ModuleNotFoundError:self.fail('Missing policy-scoped contact controller')

    def controller(self):
        c=self.cls().__new__(self.cls());c._policy_scope=None;c._policy_control=None
        c.pending=None;c.task=SimpleNamespace(_sim_step=10)
        # Budget tests isolate native actor lookup, which requires a scene.
        c._entries=lambda requests: []
        return c

    def test_no_internal_scope_means_no_policy_authority(self):
        c=self.controller()
        with self.assertRaises(ValueError):c.validate_controls({},True)

    def test_contact_cannot_smuggle_arm_motion(self):
        c=self.controller();c._policy_scope='contact';control={'left_arm':{}}
        c._policy_control=control
        with self.assertRaises(ValueError):c.validate_controls(control,True)

    def test_contact_control_identity_is_sealed(self):
        c=self.controller();c._policy_scope='contact';c._policy_control={}
        with self.assertRaises(ValueError):c.validate_controls(dict(left_gripper={}),True)

    def test_remaining_budget_cannot_be_reset_by_continuation(self):
        c=self.controller();c.pending=dict(kind='close',cursor=290,budget=300,start=10,
            arms=['arm_0'])
        c.task._sim_step=300
        packet=dict(duration_steps=11,requests=[dict(arm='arm_0',op='continue_close')])
        with self.assertRaises(ValueError):c.validate_continuation(packet)
        self.assertEqual(c.pending['cursor'],290)
        packet['duration_steps']=10
        self.assertIs(c.validate_continuation(packet),c.pending)

    def test_continuation_requires_same_membership_and_physics_clock(self):
        for wrong in ('arm','op','clock'):
            c=self.controller();c.pending=dict(kind='close',cursor=10,budget=300,start=0,arms=['arm_0'])
            packet=dict(duration_steps=1,requests=[dict(arm='arm_0',op='continue_close')])
            if wrong=='arm':packet['requests'][0]['arm']='arm_1'
            elif wrong=='op':packet['requests'][0]['op']='begin_close'
            else:c.task._sim_step=11
            with self.subTest(wrong=wrong),self.assertRaises(ValueError):c.validate_continuation(packet)

    def test_pending_operation_blocks_normal_move(self):
        c=self.controller();c.pending=dict(kind='close')
        with self.assertRaises(ValueError):c.prepare_move(dict(holding=[],action=[]))

    def test_invalid_packets_still_consume_evaluation_attempt_budget(self):
        c=self.controller();c.closed=False;c.episode_generation='e';c.sequence=0;c.audit=[]
        c.info=lambda: {}
        c.task=SimpleNamespace(_sim_step=10,_sim_time=.04,safety_abort=False,eval_success=False,
                              step_lim=3,take_action_cnt=0,last_action_result={})
        for _ in range(3):self.assertFalse(c.apply_packet({}))
        self.assertEqual(c.task.take_action_cnt,3)
        self.assertEqual(c.task._sim_step,10)

    def test_zero_step_rollback_restores_mutable_support_lease(self):
        c=self.controller();lease=SimpleNamespace(height=.74,center=(0.,0.),departed=False)
        c.entries={'a':dict(support=lease,joints=[])}
        c.book=SimpleNamespace(_records={},_tokens={},generation=1,failure=None)
        c.foundation=None;c.middle=None;c.stack_registered=False;c.top_registered=False
        snapshot=c._snapshot();lease.height=.8;lease.departed=True
        c._rollback(snapshot)
        self.assertIs(c.entries['a']['support'],lease)
        self.assertEqual(lease.height,.74);self.assertFalse(lease.departed)

    def test_projection_uses_verified_closing_normal_not_reaction_sign(self):
        import numpy as np
        from envs.task_support.stack_blocks_triarm import policy_contact as module
        fn=getattr(module,'validate_pad_projection',None);self.assertIsNotNone(fn)
        cube=np.eye(4);half=np.array([.025]*3)
        # Reaction on finger can be -X; verified closing direction is +X.
        fn(np.array([-.04,0.,0.]),np.array([1.,0.,0.]),.015,cube,half,max_travel=.05)
        with self.assertRaises(ValueError):fn(np.array([-.04,0.,0.]),np.array([-1.,0.,0.]),.015,cube,half,max_travel=.05)
        with self.assertRaises(ValueError):fn(np.array([-.04,.03,0.]),np.array([1.,0.,0.]),.015,cube,half,max_travel=.05)

    def test_oblique_center_ray_hits_box_beyond_its_support_plane(self):
        import numpy as np
        from envs.task_support.stack_blocks_triarm.policy_contact import validate_pad_projection
        normal=np.array([np.cos(.1),np.sin(.1),0.]);world=np.array([-.04,0.,0.])
        cube=np.eye(4);half=np.array([.025]*3)
        gap=float(normal@(-world)-np.abs(normal)@half)
        # Support plane touches a corner first; center ray enters the box later.
        self.assertLess((world+normal*gap)[0],-.025)
        validate_pad_projection(world,normal,gap,cube,half,max_travel=.05)
        # A parallel ray outside the actual footprint must still be rejected.
        with self.assertRaises(ValueError):
            validate_pad_projection(np.array([-.04,.04,0.]),np.array([1.,0.,0.]),.015,cube,half,max_travel=.05)

    def test_closing_ray_obeys_rotation_grazing_and_finite_joint_travel(self):
        import numpy as np
        from envs.task_support.stack_blocks_triarm.policy_contact import validate_pad_projection as fn
        c=np.eye(4);half=np.array([.025]*3);o=np.array([-.04,.025,0.]);d=np.array([1.,0.,0.])
        self.assertAlmostEqual(fn(o,d,.015,c,half,max_travel=.02),.015)
        with self.assertRaises(ValueError):fn(o,d,.015,c,half,max_travel=.014)
        with self.assertRaises(ValueError):fn(o+np.array([0.,.00001,0.]),d,.015,c,half,max_travel=.02)
        a=.4;c[:3,:3]=[[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]];c[:3,3]=[.2,.1,.3]
        self.assertAlmostEqual(fn(c[:3,:3]@np.array([-.04,0.,0.])+c[:3,3],c[:3,:3]@d,.015,c,half,max_travel=.02),.015)
        with self.assertRaises(ValueError):fn(o,d,float('nan'),np.eye(4),half,max_travel=.02)

    def test_partial_commit_exception_restores_permissions_and_drive_properties(self):
        c=self.controller();c.closed=False;c.episode_generation='e';c.sequence=0;c.audit=[];c.info=lambda:{}
        properties=dict(k=1000.,d=200.,f=100.,mode='force')
        def set_drive(k,d,force_limit,mode):properties.update(k=k,d=d,f=force_limit,mode=mode)
        j=SimpleNamespace(get_stiffness=lambda:properties['k'],get_damping=lambda:properties['d'],
            get_force_limit=lambda:properties['f'],get_drive_mode=lambda:properties['mode'],set_drive_property=set_drive)
        support=SimpleNamespace(height=.74,revoked=False)
        c.entries={'a':dict(support=support,joints=[(j,None,None)])}
        c.book=SimpleNamespace(_records={},_tokens={},generation=1,failure=None)
        c.foundation=None;c.middle=None;c.stack_registered=False;c.top_registered=False
        c.task=SimpleNamespace(_sim_step=10,_sim_time=.04,safety_abort=False,eval_success=False,
                              step_lim=3,take_action_cnt=0,last_action_result={})
        c.prepare_contact=lambda packet: {}
        def partial_commit(ticket):
            c.book._records['a']=SimpleNamespace(state='CLOSING');c.book._tokens['a']='issued'
            support.revoked=True;c.stack_registered=True;j.set_drive_property(1000.,64.,force_limit=1.,mode='force')
            raise RuntimeError('Second arm registration failed')
        c.commit_contact=partial_commit
        packet=dict(protocol='policy_contact_v2',embodiment='franka_panda_triarm',arm_joint_dims=[7,7,7],episode_generation='e',sequence=0,kind='contact',duration_steps=1,
                    requests=[dict(arm='arm_0',object='block_0',op='begin_close')])
        self.assertFalse(c.apply_packet(packet))
        self.assertEqual(c.book._records,{});self.assertEqual(c.book._tokens,{})
        self.assertFalse(support.revoked);self.assertFalse(c.stack_registered)
        self.assertEqual(properties,dict(k=1000.,d=200.,f=100.,mode='force'))
        self.assertEqual(c.task.last_action_result['executed_steps'],0)
        self.assertIn('Second arm',c.task.last_action_result['reason'])
        self.assertEqual(c.sequence,1);self.assertEqual(c.task.take_action_cnt,1)

    def test_rejected_packet_cannot_report_previous_execution(self):
        c=self.controller();c.closed=False;c.episode_generation='e';c.sequence=0;c.audit=[];c.info=lambda:{}
        c.task=SimpleNamespace(_sim_step=10,_sim_time=.04,safety_abort=False,eval_success=False,
                              step_lim=3,take_action_cnt=0,
                              last_action_result=dict(success=True,steps=50))
        self.assertFalse(c.apply_packet({}))
        self.assertEqual(c.task.last_action_result['executed_steps'],0)
        self.assertIsNone(c.task.last_action_result['execution'])

    def test_invalidated_session_cannot_execute(self):
        c=self.controller();c.closed=True
        c.task=SimpleNamespace(_sim_step=10)
        self.assertFalse(c.apply_packet({}))

    def adjustment_controller(self):
        from envs.task_support.stack_blocks_triarm.release_budget import ReleaseBudget
        c=self.controller();c.task._sim_time=.04
        c.task.scene=SimpleNamespace(get_timestep=lambda:.004)
        c.task.robot=SimpleNamespace(get_left_ee_pose=lambda:[0,0,1,1,0,0,0])
        c.task.robot.get_right_ee_pose=lambda:[0,0,1,1,0,0,0]
        c.task.robot.get_third_ee_pose=lambda:[0,0,1,1,0,0,0]
        c.release_adjustment=dict(entry=dict(index=0,side='left',arm='arm_0'),
            budget=ReleaseBudget([0,0,1,1,0,0,0],step=10,dt=.004),releasing=False)
        return c

    def test_adjustment_cannot_be_reset_by_another_ee_move(self):
        c=self.adjustment_controller();action=[0,0,.9995,1,0,0,0,1]+[0,0,1,1,0,0,0,1]*2
        fn=getattr(c,'_prepare_release_move',None);self.assertIsNotNone(fn)
        fn(dict(action_type='ee',action=action))
        with self.assertRaises(ValueError):fn(dict(action_type='ee',action=action))
        self.assertEqual(c.release_adjustment['budget'].attempts,1)

    def test_budget_hook_rejects_before_the_251st_physics_step(self):
        c=self.adjustment_controller();b=c.release_adjustment['budget']
        b.begin([0,0,.9995,1,0,0,0],[0,0,1,1,0,0,0],step=10)
        c.task._sim_step=260
        fn=getattr(c,'_check_release_step',None);self.assertIsNotNone(fn)
        with self.assertRaises(ValueError):fn()
        self.assertEqual(c.task._sim_step,260)

    def test_planned_control_length_includes_remaining_hold_budget(self):
        import numpy as np
        c=self.adjustment_controller();b=c.release_adjustment['budget']
        b.begin([0,0,.9995,1,0,0,0],[0,0,1,1,0,0,0],step=10)
        c.task._sim_step=200
        fn=getattr(c,'_check_release_control_length',None);self.assertIsNotNone(fn)
        fn({'left_arm':dict(position=np.zeros((60,7)))})
        with self.assertRaises(ValueError):fn({'left_arm':dict(position=np.zeros((61,7)))})

    def test_successful_release_is_not_counted_as_adjustment_hold(self):
        c=self.adjustment_controller();c.release_adjustment['releasing']=True
        c.task._sim_step=1000
        fn=getattr(c,'_check_release_step',None);self.assertIsNotNone(fn);fn()

    def test_invalidated_session_clears_adjustment_state(self):
        c=self.adjustment_controller();c.book=SimpleNamespace(fault=lambda reason:None)
        c.invalidate();self.assertIsNone(c.release_adjustment)

    def test_faulted_zero_step_rollback_does_not_restore_adjustment(self):
        c=self.adjustment_controller();c.entries={};c.pending=None
        c.book=SimpleNamespace(_records={},_tokens={},generation=1,failure=None,fault=lambda reason:None)
        c.foundation=None;c.middle=None;c.stack_registered=False;c.top_registered=False
        snapshot=c._snapshot();c.book.failure='collision stop';c.release_adjustment=None
        c._rollback(snapshot)
        self.assertIsNone(c.release_adjustment)

    def test_adjustment_cannot_move_another_arm_as_a_side_effect(self):
        c=self.adjustment_controller()
        c.task.robot.get_right_ee_pose=lambda:[0,0,1,1,0,0,0]
        c.task.robot.get_third_ee_pose=lambda:[0,0,1,1,0,0,0]
        action=[0,0,.9995,1,0,0,0,1]+[0,0,1,1,0,0,0,1]*2
        action[8]=.1
        with self.assertRaises(ValueError):c._prepare_release_move(dict(action_type='ee',action=action))
        self.assertEqual(c.release_adjustment['budget'].attempts,0)

    def test_joint_hold_cannot_hide_new_joint_motion(self):
        c=self.adjustment_controller();b=c.release_adjustment['budget']
        b.begin([0,0,.9995,1,0,0,0],[0,0,1,1,0,0,0],step=10)
        for side in ('left','right','third'):
            setattr(c.task.robot,side+'_arm_joints',[SimpleNamespace(get_drive_target=lambda:[0.])]*7)
        packet=dict(action_type='qpos',action=([0.]*7+[1.])*3)
        c._prepare_release_move(packet)
        packet['action'][0]=.001
        with self.assertRaises(ValueError):c._prepare_release_move(packet)

    def test_release_feedback_keeps_full_precision_and_cannot_mutate_budget(self):
        c=self.adjustment_controller();fn=getattr(c,'_release_adjustment_info',None)
        self.assertIsNotNone(fn)
        c.release_adjustment['budget'].reference[1]=-.07978179802880951
        result=fn();self.assertEqual(result['reference_pose'][1],-.07978179802880951)
        self.assertEqual(result['arm'],'arm_0')
        result['reference_pose'][1]=9.
        self.assertEqual(c.release_adjustment['budget'].reference[1],-.07978179802880951)

    def test_valid_issued_attempt_stays_charged_after_zero_step_planning_failure(self):
        c=self.adjustment_controller();c.entries={};c.pending=None
        c.book=SimpleNamespace(_records={},_tokens={},generation=1,failure=None)
        c.foundation=None;c.middle=None;c.stack_registered=False;c.top_registered=False
        snapshot=c._snapshot()
        c.release_adjustment['budget'].begin([0,0,.9995,1,0,0,0],[0,0,1,1,0,0,0],step=10)
        c._rollback(snapshot)
        self.assertEqual(c.release_adjustment['budget'].attempts,1)
        self.assertFalse(c.release_adjustment['budget'].ready)
        self.assertEqual(c.release_adjustment['budget'].start,10)

    def test_real_step_method_checks_budget_before_advancing_scene(self):
        from envs._base_task import Base_Task
        c=self.adjustment_controller();c.entries={};t=c.task
        b=c.release_adjustment['budget']
        b.begin([0,0,.9995,1,0,0,0],[0,0,1,1,0,0,0],step=10)
        t._sim_step=259;t._sim_time=259*.004;t.robot_mode='tri_arm';t._triarm_contact=c
        t.robot.apply_passive_forces=lambda:None
        t._get_execution_guard=lambda:SimpleNamespace(check=lambda stage:True)
        steps=[];t.scene.step=lambda:steps.append(True)
        Base_Task._step_scene(t)
        self.assertEqual(t._sim_step,260);self.assertEqual(len(steps),1)
        with self.assertRaises(ValueError):Base_Task._step_scene(t)
        self.assertEqual(t._sim_step,260);self.assertEqual(len(steps),1)

if __name__=='__main__':unittest.main()
