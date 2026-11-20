"""Behavior of the real task oracle with deterministic physics-boundary doubles.

No expert script, planned path, or success flag is used to complete a task.
SAPIEN poses and the production footprint/region calculations remain real.
"""
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import sapien

from envs._base_task import Base_Task
from envs.place_three_objects_tray_triarm import place_three_objects_tray_triarm as Task
from envs.place_three_objects_tray_triarm_geometry import compute_tray_regions


class Actor:
    def __init__(self, name, p):
        self.actor = NS(name=name)
        self.pose = sapien.Pose(p, [.5, .5, .5, .5])

    def get_pose(self):
        return self.pose

    def get_name(self):
        return self.actor.name


class Robot:
    def __init__(self):
        self.q = [np.zeros(7) for _ in range(3)]
        self.open = [True]*3
        for side in ('left', 'right', 'third'):
            # Deliberately identical names across separate robot bodies.
            entity = NS(name='finger')
            link = NS(entity=entity, get_name=lambda: 'finger')
            setattr(self, side+'_gripper', [(NS(child_link=link), 1, 0)])

    def get_left_arm_real_jointState(self): return self.q[0].copy()
    def get_right_arm_real_jointState(self): return self.q[1].copy()
    def get_third_arm_real_jointState(self): return self.q[2].copy()
    def is_left_gripper_open(self): return self.open[0]
    def is_right_gripper_open(self): return self.open[1]
    def is_third_gripper_open(self): return self.open[2]


class SuccessTest(TestCase):
    def setUp(self):
        self.task = t = Task()
        t._sim_step, t._sim_time = 0, 0.
        t.robot = Robot()
        t.plan_success = True
        t.left_joint_path = t.right_joint_path = t.third_joint_path = []
        self.contacts = []
        t.scene = NS(get_contacts=lambda: self.contacts)
        t.bottle = Actor('bottle', [-.3, 0, .3])
        t.cup = Actor('cup', [.3, 0, .3])
        t.block = Actor('block', [0, .3, .3])
        self.actors = [t.bottle, t.cup, t.block]
        t.tray_surface_z = .3
        transform = np.eye(4)
        transform[2, 3] = .3
        t.tray_regions = compute_tray_regions(transform, [.143, .105], {
            'left': [.03382,.03433], 'right': [.04321,.04345],
            'center': [.01894,.07535]}, gap=.012, clearance=.006)
        self.reset()

    def reset(self):
        t = self.task
        if hasattr(t, '_reset_success_tracking'):
            t._reset_success_tracking()
        else:  # Reproduce the existing task before the fix, without import errors.
            for key in ('bottle_grasped_by_arm_0','bottle_placed_left',
                        'cup_grasped_by_arm_1','cup_placed_right',
                        'block_grasped_by_arm_2','block_placed_center'):
                setattr(t, key, False)
            t.arm_motion_valid = dict.fromkeys(('arm_0','arm_1','arm_2'),False)
            t.stable_observation_count = 0
            t._last_stable_poses = None
            t._success_latched = False

    def advance(self, n=1, dt=.01):
        def physics_step(t):
            t._sim_step += 1
            t._sim_time += dt
        with patch.object(Base_Task, '_step_scene', physics_step):
            for _ in range(n):
                self.task._step_scene()

    def touch(self, actor_index, arm_index):
        link = getattr(self.task.robot, ('left','right','third')[arm_index]+'_gripper')[0][0].child_link
        self.contacts = [NS(bodies=[NS(entity=self.actors[actor_index].actor),NS(entity=link.entity)])]

    def perform_roles(self, wrong_arm=False):
        for i, actor in enumerate(self.actors):
            self.touch(i, (i+1)%3 if wrong_arm else i)
            self.task.robot.open[i] = False
            self.advance()
            self.task.robot.q[i][0] += .1
            actor.pose = sapien.Pose(actor.pose.p+[0,0,.04], actor.pose.q)
            self.advance()
            self.contacts = []
            self.task.robot.open[i] = True
        self.place()

    def place(self):
        for actor, name, region in zip(self.actors, ('bottle','cup','block'), ('left','right','center')):
            actor.pose = self.task._target_pose(region,name)
        self.advance()

    def test_policy_physics_completes_without_expert_paths_or_manual_flags(self):
        self.perform_roles()
        self.advance(60)
        self.assertTrue(self.task.check_success())
        self.assertTrue(all(self.task.arm_motion_valid.values()))

    def test_repeated_queries_never_advance_stability(self):
        self.perform_roles()
        count = self.task.stable_observation_count
        for _ in range(100):
            self.assertFalse(self.task.check_success())
        self.assertEqual(self.task.stable_observation_count, count)

    def test_stability_is_elapsed_simulation_time(self):
        self.perform_roles()
        self.advance(30, .01)
        self.assertFalse(self.task.check_success())
        self.advance(150, .001)
        self.assertTrue(self.task.check_success())

    def test_final_layout_without_role_history_is_not_success(self):
        self.place()
        self.advance(60)
        self.assertFalse(self.task.check_success())

    def test_same_link_names_do_not_allow_wrong_arm_role(self):
        self.perform_roles(wrong_arm=True)
        self.advance(60)
        self.assertFalse(self.task.check_success())
        self.assertFalse(self.task.bottle_grasped_by_arm_0)

    def test_gripper_only_motion_is_not_arm_motion(self):
        self.task.robot.q[0][-1] = .7
        self.advance()
        self.assertFalse(self.task.arm_motion_valid['arm_0'])

    def test_old_failed_plan_does_not_override_physical_completion(self):
        self.perform_roles()
        self.task.plan_success = False
        self.advance(60)
        self.assertTrue(self.task.check_success())

    def test_any_arm_contact_blocks_release_and_resets_dwell(self):
        self.perform_roles()
        self.advance(30)
        self.touch(0, 2)
        self.advance()
        self.assertEqual(self.task.stable_observation_count, 0)
        self.contacts = []
        self.advance(30)
        self.assertFalse(self.task.check_success())
        self.advance(20)
        self.assertTrue(self.task.check_success())

    def test_closed_gripper_prevents_success(self):
        self.perform_roles()
        self.task.robot.open[2] = False
        self.advance(60)
        self.assertFalse(self.task.check_success())

    def test_upside_down_is_not_upright(self):
        self.place()
        self.task.bottle.pose = sapien.Pose(self.task.bottle.pose.p, [.5,-.5,-.5,.5])
        self.assertFalse(self.task._actor_upright_on_surface(self.task.bottle))

    def test_rotation_in_place_resets_stability(self):
        self.perform_roles()
        self.advance(30)
        from transforms3d.quaternions import axangle2quat, qmult
        actor = self.task.cup
        for i in range(60):
            actor.pose = sapien.Pose(actor.pose.p, qmult(axangle2quat([0,0,1], (i+1)*.003), [.5,.5,.5,.5]))
            self.advance()
        self.assertFalse(self.task.check_success())

    def test_out_of_region_breaks_stability(self):
        self.perform_roles()
        self.advance(30)
        self.task.block.pose = sapien.Pose([0,.3,.3],[.5,.5,.5,.5])
        self.advance()
        self.place()
        self.advance(30)
        self.assertFalse(self.task.check_success())
        self.advance(20)
        self.assertTrue(self.task.check_success())

    def test_new_episode_clears_evidence_and_terminal_latch(self):
        self.perform_roles()
        self.advance(60)
        self.assertTrue(self.task.check_success())
        self.reset()
        self.advance(60)
        self.assertFalse(self.task.check_success())
        self.assertFalse(any(self.task.arm_motion_valid.values()))

    def test_lateral_contact_push_is_not_lift(self):
        self.touch(0,0)
        self.task.robot.open[0] = False
        self.advance()
        self.task.robot.q[0][0] = .1
        actor = self.task.bottle
        actor.pose = sapien.Pose(actor.pose.p+[.04,0,0],actor.pose.q)
        self.advance()
        self.assertFalse(self.task.bottle_grasped_by_arm_0)

    def test_lost_contact_cannot_accumulate_unobserved_lift(self):
        self.touch(0,0)
        self.task.robot.open[0] = False
        self.advance()
        self.contacts = []
        self.advance()
        self.task.robot.q[0][0] = .1
        actor = self.task.bottle
        actor.pose = sapien.Pose(actor.pose.p+[0,0,.04],actor.pose.q)
        self.touch(0,0)
        self.advance()
        self.assertFalse(self.task.bottle_grasped_by_arm_0)

    def test_slow_drift_cannot_accumulate_stable_window(self):
        self.perform_roles()
        actor = self.task.block
        # 5mm/s is below instantaneous speed tolerance but travels >1.5mm
        # within the required 0.4s. No individual interval can qualify.
        for i in range(70):
            actor.pose = sapien.Pose(actor.pose.p+[0,.00005,0],actor.pose.q)
            self.advance()
            self.assertFalse(self.task.check_success())

    def test_contact_uses_entity_not_duplicate_link_name(self):
        self.touch(0,2)
        self.assertFalse(self.task._actor_contacts_arm_gripper(self.task.bottle,'arm_0'))
        self.assertTrue(self.task._actor_contacts_arm_gripper(self.task.bottle,'arm_2'))

    def test_planned_path_does_not_count_as_actual_motion(self):
        self.task.left_joint_path = [{'status':'Success','position':[[0]*6,[1]*6]}]
        self.task._update_motion_evidence()
        self.assertFalse(self.task.arm_motion_valid['arm_0'])

    def test_setup_disables_previous_episode_tracker_during_initialization(self):
        self.perform_roles()
        self.advance(60)
        self.assertTrue(self.task.check_success())
        def initialize(t, **kwargs):
            self.assertFalse(t._success_tracking_ready)
            t._sim_step, t._sim_time = 0, 0.
        with patch.object(Base_Task, '_init_task_env_', initialize):
            self.task.setup_demo(robot_mode='tri_arm')
        self.assertFalse(self.task.check_success())
        self.assertFalse(any(self.task.arm_motion_valid.values()))
