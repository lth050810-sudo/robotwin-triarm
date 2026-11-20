"""Contact adapter tests with explicit native-contact boundary fixtures."""
import json
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path('/root/robotwin-triarm/RoboTwin-src');sys.path.insert(0,str(ROOT))
import sapien
from envs.robot.triarm_contact import ContactController
if os.getenv('CONTACT_CANDIDATE'):
    spec=importlib.util.spec_from_file_location('envs.robot.contact_candidate',os.environ['CONTACT_CANDIDATE'])
    candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
    ContactController=candidate.ContactController


class Entity:
    def __init__(self,name,pose=None):
        self.name=name;self.pose=pose or sapien.Pose();self.body=NS(linear_velocity=np.zeros(3))
    def find_component_by_type(self,_):return self.body


class Joint:
    def __init__(self,name,parent,opening):
        self.name=name;self.parent_link=parent;self.target=np.array([opening],dtype=np.float32)
        self.k=1000.;self.d=200.;self.limit=3.4e38;self.mode='force'
        material=NS(static_friction=.3,dynamic_friction=.3,restitution=.1)
        shape=NS(physical_material=material,contact_offset=.01,rest_offset=0.)
        self.child_link=NS(name=name,entity=Entity(name),mass=1.,collision_shapes=[shape])
    def get_name(self):return self.name
    def get_drive_target(self):return self.target.copy()
    def get_stiffness(self):return self.k
    def get_damping(self):return self.d
    def get_force_limit(self):return self.limit
    def get_drive_mode(self):return self.mode
    def set_drive_property(self,k,d,force_limit,mode='force'):
        self.k=k;self.d=d;self.limit=force_limit;self.mode=mode


class ControllerTests(unittest.TestCase):
    def setUp(self):
        # These static contact fixtures have no physics/integration interval.
        # Solver-time pose capture is exercised separately by contact-time tests.
        static_points=patch.object(ContactController,'finger_contact_points',
            lambda c,first,second:c._points(first,second,first.pose.to_transformation_matrix()))
        static_points.start();self.addCleanup(static_points.stop)
        self.profile=json.loads(Path(os.getenv('PROFILE_CANDIDATE',ROOT/'env_cfg/stack_blocks_triarm_contact.json')).read_text())
        patcher=patch('mplib.sapien_utils.conversion.convert_object_name',lambda e:e.name+'_'+str(id(e)))
        patcher.start();self.addCleanup(patcher.stop)
        self.actors=[Entity('same_name',sapien.Pose([0,0,.740947],[.5,.5,.5,.5])) for _ in range(3)]
        self.table=Entity('table');self.contacts=[]
        scene=NS(get_timestep=lambda:.004,get_all_actors=lambda:self.actors,get_contacts=lambda:self.contacts)
        self.physics=NS(enable_pcm=False,enable_tgs=True)
        scene.physx_system=NS(get_config=lambda:self.physics)
        robot=NS()
        for i,side in enumerate(('left','right','third')):
            anchor=NS(name=side+'_wrist',entity=Entity(side+'_wrist'))
            opening=.04
            joints=[Joint('panda_finger_joint'+str(n),anchor,opening) for n in (1,2)]
            setattr(robot,side+'_urdf_path',str(ROOT/'assets/embodiments/franka-panda/panda.urdf'))
            setattr(robot,side+'_arm_joints',[None]*7)
            art=Entity(side);art.velocity=np.zeros(2);art.get_qvel=lambda art=art:art.velocity.copy()
            art.get_active_joints=lambda joints=joints:joints
            art.get_qpos=lambda joints=joints:np.array([j.get_drive_target()[0] for j in joints])
            setattr(robot,side+'_entity',art);setattr(robot,side+'_gripper',[(j,1,0) for j in joints])
            setattr(robot,side+'_gripper_scale',[0.,opening])
        self.task=NS(robot_mode='tri_arm',scene=scene,ep_num=0,_sim_step=0,robot=robot,table=self.table,table_z_bias=0.,
                     LOCAL_MIN=np.array([-.07535,-.000947,-.01904]),LOCAL_MAX=np.array([.07536,.05130,.01886]))
        for i,e in enumerate(self.actors):setattr(self.task,'block_'+str(i),NS(actor=e))
        self.manager=ContactController(self.task,self.profile)
        self.target=self.actors[0];self.entry=self.manager.entries[id(self.target)]
        self.control={'left_gripper':dict(result=[0.]*300,num_step=300,per_step=0.)}
        self.contacts.append(self.contact(self.target,self.table,[0,0,.74],[0,0,1],[0,0,.001962]))
    def contact(self,a,b,p,n,impulse):
        return NS(bodies=[NS(entity=a),NS(entity=b)],points=[NS(position=np.array(p),normal=np.array(n),impulse=np.array(impulse),separation=0.)])
    def begin(self):
        token=self.manager.issue_grasp(self.target,'arm_0')
        return self.manager.begin_action(token,self.control)
    def add_finger_contact(self,**kw):
        finger=self.entry['fingers'][0].entity
        self.contacts.append(self.contact(finger,kw.get('target',self.target),kw.get('point',np.asarray(self.profile['pads'][0][0]['triangles'][0]).mean(0)),kw.get('normal',[0,1,0]),kw.get('impulse',[0,.004,0])))
    def answer(self,pairs=None):
        return dict(collisions=pairs or [(self.entry['key'],self.entry['finger_keys'][0])],warnings=[],checked_pairs=1)
    def test_current_support_must_exist_before_pickup_permission(self):
        self.contacts=[]
        with self.assertRaises(ValueError):self.begin()
    def test_actual_scene_pcm_mismatch_rejects_the_profile(self):
        self.physics.enable_pcm=True
        with self.assertRaises(ValueError):ContactController(self.task,self.profile)
    def test_actual_scene_solver_mismatch_rejects_the_profile(self):
        self.physics.enable_tgs=False
        with self.assertRaises(ValueError):ContactController(self.task,self.profile)
    def test_registered_grasp_preserves_300_frames_and_sets_bounded_drive(self):
        control=self.begin();g=control['left_gripper']
        self.assertEqual(g['num_step'],300);self.assertEqual(len(g['result']),300)
        self.assertEqual(self.entry['joints'][0][0].get_force_limit(),1.)
        self.assertAlmostEqual(g['result'][-1]*.04,.004,places=6)
    def test_same_name_foreign_actor_is_rejected(self):
        with self.assertRaises(ValueError):self.manager.issue_grasp(Entity('same_name'),'arm_0')
    def test_policy_cannot_borrow_expert_grasp(self):
        self.begin()
        with self.assertRaises(ValueError):self.manager.validate_controls({},policy=True)
    def test_concurrent_arm_motion_is_rejected_before_record_created(self):
        self.control['third_arm']={'position':[[0]*6],'velocity':[[0]*6]}
        with self.assertRaises(ValueError):self.begin()
        self.assertIsNone(self.manager.book.record(self.target))
    def test_valid_finger_contact_does_not_hide_wrist_collision(self):
        self.begin();self.add_finger_contact();other=(self.entry['key'],'left_wrist')
        result=self.manager.classify_current(self.answer([(self.entry['key'],self.entry['finger_keys'][0]),other]))
        self.assertEqual(result['collisions'],[other])
    def test_native_collision_without_contact_evidence_rejected(self):
        self.begin()
        with self.assertRaises(ValueError):self.manager.classify_current(self.answer())
    def test_wrong_object_contact_cannot_supply_evidence(self):
        self.begin();self.add_finger_contact(target=self.actors[1])
        with self.assertRaises(ValueError):self.manager.classify_current(self.answer())
    def test_finger_backside_is_not_authorized(self):
        self.begin();self.add_finger_contact(point=[.05,.012,0])
        with self.assertRaises(ValueError):self.manager.classify_current(self.answer())
    def test_force_limit_is_enforced_in_adapter(self):
        self.begin();self.add_finger_contact(impulse=[0,.044,0])
        with self.assertRaises(ValueError):self.manager.classify_current(self.answer())
    def test_removed_actor_invalidates_record(self):
        self.begin();self.actors.pop(0)
        with self.assertRaises(ValueError):self.manager.active_entries()
    def test_unvalidated_faster_profile_is_rejected(self):
        self.profile['target_speed_m_s']=.04
        with self.assertRaises(ValueError):ContactController(self.task,self.profile)
    def test_nonfinite_support_impulse_is_not_contact_evidence(self):
        self.contacts[0].points[0].impulse[2]=float('nan')
        with self.assertRaises(ValueError):self.begin()
    def test_nonfinite_support_position_is_rejected(self):
        self.contacts[0].points[0].position[2]=float('nan')
        with self.assertRaises(ValueError):self.begin()
    def test_nonfinite_support_normal_is_rejected(self):
        self.contacts[0].points[0].normal=self.contacts[0].points[0].normal.astype(float)
        self.contacts[0].points[0].normal[2]=float('nan')
        with self.assertRaises(ValueError):self.begin()
    def release_operation(self):
        self.begin();self.manager.finish_action=lambda success:None
        for step in range(1,21):
            self.manager.book.observe(self.target,step=step,dt=.004,bilateral=True,separated=False,stable=True)
        self.task._sim_step=20;self.manager.active_action=None
        self.task.SURFACE_Z=.740;self.task.GOALS=[(0.,0.)]*3;self.task.ZONE_HALF=np.array([.12,.10])
        self.task.sort_zones=[self.table]*3;self.task.get_sort_target=lambda arm:[0.,0.,.741,1.,0.,0.,0.]
        place,release=self.manager.issue_place(self.target,'arm_0',self.task.get_sort_target(None))
        self.manager.begin_action(place,{});self.manager.active_action=None
        start=.8
        for joint,_,_ in self.entry['joints']:joint.target[:]=start*.04
        vals=np.r_[np.linspace(start,1.,200),np.ones(100)]
        self.control={'left_gripper':dict(result=vals,num_step=300,per_step=(1-start)/200)}
        return release
    def test_release_in_air_is_rejected_before_opening(self):
        release=self.release_operation();self.contacts=[]
        with self.assertRaises(ValueError):self.manager.begin_action(release,self.control)
        self.assertEqual(self.manager.book.record(self.target).state,'HELD')
    def test_release_requires_loaded_support_not_only_proximity(self):
        release=self.release_operation();self.contacts[0].points[0].impulse=np.zeros(3)
        with self.assertRaises(ValueError):self.manager.begin_action(release,self.control)
    def test_release_on_registered_loaded_support_is_allowed(self):
        release=self.release_operation();self.manager.begin_action(release,self.control)
        self.assertEqual(self.manager.book.record(self.target).state,'RELEASING')
    def test_changed_physics_timestep_invalidates_contact_calibration(self):
        self.begin();self.add_finger_contact();self.task.scene.get_timestep=lambda:.002
        with self.assertRaises(ValueError):self.manager.classify_current(self.answer())
    def test_nonfinite_initial_timestep_is_rejected(self):
        self.task.scene.get_timestep=lambda:float('nan')
        with self.assertRaises(ValueError):ContactController(self.task,self.profile)
    def test_near_native_support_point_is_geometry_evidence_not_loaded_support(self):
        self.begin();self.entry['support'].kind='placement'
        point=self.contacts[0].points[0];point.separation=.0002;point.impulse=np.zeros(3)
        actual,allowed,force=self.manager._check_support(self.entry,self.entry['support'])
        self.assertFalse(actual);self.assertTrue(allowed);self.assertEqual(force,0.)
    def test_near_support_wrong_normal_is_rejected_even_without_force(self):
        self.begin();self.entry['support'].kind='placement'
        point=self.contacts[0].points[0];point.separation=.0002;point.impulse=np.zeros(3);point.normal=np.array([1.,0.,0.])
        with self.assertRaises(ValueError):self.manager._check_support(self.entry,self.entry['support'])
    def test_distant_or_missing_native_support_points_cannot_authorize_collision(self):
        self.begin();self.entry['support'].kind='placement'
        point=self.contacts[0].points[0];point.separation=.002;point.impulse=np.zeros(3)
        self.assertFalse(self.manager._check_support(self.entry,self.entry['support'])[1])
        self.contacts=[]
        self.assertFalse(self.manager._check_support(self.entry,self.entry['support'])[1])
    def test_unused_operation_cannot_be_replayed_later_in_episode(self):
        token=self.manager.issue_grasp(self.target,'arm_0');self.task._sim_step=100000
        with self.assertRaises(ValueError):self.manager.begin_action(token,self.control)
    def test_actual_jaw_speed_is_checked_before_contact(self):
        self.begin();self.task.robot.left_entity.velocity[0]=-.05
        with self.assertRaises(ValueError):self.manager.classify_current(dict(collisions=[],warnings=[],checked_pairs=1))
    def test_nonfinite_joint_velocity_rejected(self):
        self.begin();self.task.robot.left_entity.velocity[0]=float('nan')
        with self.assertRaises(ValueError):self.manager.classify_current(dict(collisions=[],warnings=[],checked_pairs=1))
    def test_drive_force_limit_cannot_be_silently_reset(self):
        self.begin();self.entry['joints'][0][0].limit=100.
        with self.assertRaises(ValueError):self.manager.classify_current(dict(collisions=[],warnings=[],checked_pairs=1))
    def test_invalid_drive_gain_rejected(self):
        self.begin();self.entry['joints'][0][0].d=float('nan')
        with self.assertRaises(ValueError):self.manager.classify_current(dict(collisions=[],warnings=[],checked_pairs=1))
    def test_closing_force_does_not_switch_mid_closure_after_verified_hold(self):
        self.profile['holding_drive_force_N']=3.
        self.manager=ContactController(self.task,self.profile);self.entry=self.manager.entries[id(self.target)]
        self.begin();self.add_finger_contact()
        second=self.entry['fingers'][1].entity
        self.contacts.append(self.contact(second,self.target,np.asarray(self.profile['pads'][0][1]['triangles'][0]).mean(0),[0,-1,0],[0,-.004,0]))
        for step in range(1,20):
            self.task._sim_step=step;self.manager.classify_current(self.answer())
            self.assertEqual(self.entry['joints'][0][0].limit,1.)
        self.task._sim_step=20;self.manager.classify_current(self.answer())
        self.assertEqual(self.entry['record'].state,'HELD')
        self.assertEqual(self.entry['joints'][0][0].limit,1.)


    def test_profile_cannot_expand_any_calibrated_limit(self):
        bounds={'closing_displacement_m':.01,'unilateral_seconds':.4,'lost_contact_seconds':.02,
                'slip_m':.003,'turn_rad':.05,'step_slip_m':.0002,'step_turn_rad':.002,'support_speed_m_s':.1}
        for name,value in bounds.items():
            with self.subTest(name=name):
                profile=json.loads(json.dumps(self.profile));profile[name]=value*2
                with self.assertRaises(ValueError):ContactController(self.task,profile)
    def test_profile_cannot_change_calibrated_pad_geometry_or_asset(self):
        mutations=[(0,0,'upper',[1.,1.,1.]),(0,0,'surface',0.),(0,0,'normal_cosine',.1),
                   (0,0,'reaction',[1,0,0]),(2,0,'mesh_sha256','0'*64)]
        for arm,finger,key,value in mutations:
            with self.subTest(key=key):
                profile=json.loads(json.dumps(self.profile));profile['pads'][arm][finger][key]=value
                with self.assertRaises(ValueError):ContactController(self.task,profile)
        profile=json.loads(json.dumps(self.profile))
        profile['pads'][2][0]['triangles'][0][0][0]+=.01
        with self.assertRaises(ValueError):ContactController(self.task,profile)
    def test_profile_scene_flags_require_boolean_values(self):
        self.profile['scene_physics']['enable_pcm']=0
        with self.assertRaises(ValueError):ContactController(self.task,self.profile)
    def assert_bad_release(self,build):
        release=self.release_operation();control=build(self.control)
        with patch.object(self.manager,'_approach_support') as approach:
            with self.assertRaises(ValueError):self.manager.begin_action(release,control)
            approach.assert_not_called()
        self.assertEqual(self.task._sim_step,20)
        self.assertEqual(self.manager.book.record(self.target).state,'HELD')
    def test_release_rejects_arm_only_before_feedback(self):
        self.assert_bad_release(lambda c:{'left_arm':{'position':[[0,0]]}})
    def test_release_rejects_other_gripper_before_feedback(self):
        self.assert_bad_release(lambda c:{'right_gripper':c['left_gripper']})
    def test_release_rejects_closing_before_feedback(self):
        self.assert_bad_release(lambda c:{'left_gripper':dict(result=np.zeros(300),num_step=300,per_step=0.)})
    def test_release_rejects_concurrent_motion_before_feedback(self):
        self.assert_bad_release(lambda c:dict(c,third_arm={'position':[[0,0]]}))
    def test_release_rejects_nonfinite_stream_before_feedback(self):
        self.assert_bad_release(lambda c:{'left_gripper':dict(result=[float('nan')]*300,num_step=300,per_step=0.)})
    def test_release_rejects_noncalibrated_duration_before_feedback(self):
        self.assert_bad_release(lambda c:{'left_gripper':dict(result=[1.]*301,num_step=301,per_step=.001)})
    def observe_releasing(self,start,count,force):
        self.contacts[0].points[0].impulse=np.array([0.,0.,force*.004])
        for step in range(start,start+count):
            self.task._sim_step=step
            self.manager.classify_current(dict(collisions=[],warnings=[],checked_pairs=1))
    def test_zero_load_cannot_confirm_release(self):
        release=self.release_operation();self.manager.begin_action(release,self.control)
        self.observe_releasing(21,12,0.)
        self.assertEqual(self.manager.book.record(self.target).state,'RELEASING')
    def test_subthreshold_load_cannot_confirm_release(self):
        release=self.release_operation();self.manager.begin_action(release,self.control)
        self.observe_releasing(21,12,.04)
        self.assertEqual(self.manager.book.record(self.target).state,'RELEASING')
    def test_load_loss_resets_release_stability(self):
        release=self.release_operation();self.manager.begin_action(release,self.control)
        self.observe_releasing(21,6,.49);self.observe_releasing(27,1,0.);self.observe_releasing(28,6,.49)
        self.assertEqual(self.manager.book.record(self.target).state,'RELEASING')
        self.observe_releasing(34,4,.49)
        self.assertIsNone(self.manager.book.record(self.target))
    def test_sustained_loaded_support_confirms_release(self):
        release=self.release_operation();self.manager.begin_action(release,self.control)
        self.observe_releasing(21,10,.49)
        self.assertIsNone(self.manager.book.record(self.target))


if __name__=='__main__':unittest.main(verbosity=2)
