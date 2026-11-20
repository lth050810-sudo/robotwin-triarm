from copy import deepcopy

import numpy as np
import sapien

from ._base_task import Base_Task
from ._GLOBAL_CONFIGS import GRASP_DIRECTION_DIC
from .place_three_objects_tray_triarm_geometry import (
    compute_tray_regions,
    footprint_in_region,
)
from .utils import Action, ArmTag, create_actor, rand_pose


class place_three_objects_tray_triarm(Base_Task):
    SUCCESS_STABLE_SECONDS = 0.4
    _SUCCESS_ROLES = (
        ("bottle", "left", "left", "bottle_grasped_by_arm_0", "bottle_placed_left"),
        ("cup", "right", "right", "cup_grasped_by_arm_1", "cup_placed_right"),
        ("block", "center", "third", "block_grasped_by_arm_2", "block_placed_center"),
    )
    BOTTLE_ASSET = "001_bottle/base13"
    CUP_ASSET = "021_cup/base0"
    BLOCK_ASSET = "086_woodenblock/base3"
    TRAY_ASSET = "008_tray/base3"

    ASSET_SPECS = {
        "bottle": {
            "modelname": "001_bottle",
            "model_id": 13,
            "stable_q": [0.5, 0.5, 0.5, 0.5],
            "footprint_half_extents": [0.03382, 0.03433],
            "height": 0.24794,
        },
        "cup": {
            "modelname": "021_cup",
            "model_id": 0,
            "stable_q": [0.5, 0.5, 0.5, 0.5],
            "footprint_half_extents": [0.04321, 0.04345],
            "height": 0.08951,
        },
        "block": {
            "modelname": "086_woodenblock",
            "model_id": 3,
            "stable_q": [0.5, 0.5, 0.5, 0.5],
            "footprint_half_extents": [0.01894, 0.07535],
            "height": 0.05224,
        },
        "tray": {
            "modelname": "008_tray",
            "model_id": 3,
            "stable_q": [0.706527, 0.706483, -0.0291356, -0.0291767],
            "inner_half_extents": [0.143, 0.105],
        },
    }

    def setup_demo(self, **kwags):
        if kwags.get('robot_metadata',{}).get('embodiment')=='franka_panda_triarm':
            raise NotImplementedError('This task is not migrated to Panda; use stack_blocks_triarm')
        if kwags.get("robot_mode") != "tri_arm":
            raise ValueError("place_three_objects_tray_triarm requires robot_mode: tri_arm")
        # setup also steps physics; do not read previous episode actors there.
        self._success_tracking_ready = False
        super()._init_task_env_(**kwags)
        self._reset_success_tracking()

    def _reset_success_tracking(self):
        self._success_latched = False
        self._success_tracking_ready = True
        self._success_last_step = self._sim_step
        self._success_last_time = self._sim_time
        self._success_previous_poses = [deepcopy(getattr(self, r[0]).get_pose()) for r in self._SUCCESS_ROLES]
        self._success_joint_min = []
        self._success_joint_max = []
        self._grasp_contact_start = [None] * 3
        for name, region, side, grasped, placed in self._SUCCESS_ROLES:
            setattr(self, grasped, False)
            setattr(self, placed, False)
            joints = np.asarray(getattr(self.robot, f"get_{side}_arm_real_jointState")()[:-1], dtype=float)
            self._success_joint_min.append(joints.copy())
            self._success_joint_max.append(joints.copy())
        self.arm_motion_valid = {f"arm_{i}": False for i in range(3)}
        self.stable_observation_count = 0  # physical samples, never query count
        self._stable_since = None
        self._last_stable_poses = None
        self._success_candidate = False

    def _step_scene(self):
        super()._step_scene()
        if getattr(self, "_success_tracking_ready", False):
            self._update_success_tracking()

    def load_actors(self):
        self.bottle_grasped_by_arm_0 = False
        self.bottle_placed_left = False
        self.cup_grasped_by_arm_1 = False
        self.cup_placed_right = False
        self.block_grasped_by_arm_2 = False
        self.block_placed_center = False
        self.arm_motion_valid = {"arm_0": False, "arm_1": False, "arm_2": False}
        self.stable_observation_count = 0
        self._last_stable_poses = None
        self._success_latched = False

        # Sampling must finish before scene mutation: a later object's empty
        # feasible region invalidates the entire candidate, including the tray.
        poses = self._sample_actor_layout()
        for name in ("tray", "bottle", "cup", "block"):
            spec = self.ASSET_SPECS[name]
            actor = create_actor(
                scene=self,
                pose=poses[name],
                modelname=spec["modelname"],
                model_id=spec["model_id"],
                convex=True,
                is_static=name == "tray",
            )
            if actor is None:
                raise RuntimeError(f"failed to load verified asset {spec['modelname']}")
            setattr(self, name, actor)

        self.tray.set_name("triarm_tray")
        self.bottle.set_name("triarm_bottle")
        self.cup.set_name("triarm_cup")
        self.block.set_name("triarm_block")
        for actor in (self.bottle, self.cup, self.block):
            actor.set_mass(0.05)
        self.add_prohibit_area(self.tray, padding=0.08)
        self.add_prohibit_area(self.bottle, padding=0.06)
        self.add_prohibit_area(self.cup, padding=0.06)
        self.add_prohibit_area(self.block, padding=0.06)
        self._refresh_tray_regions()

    def _sample_actor_layout(self, max_layout_attempts=50):
        """Return a fully checked layout, or fail within a finite total budget.

        Preserve the original domains, sample order, per-object budget, circle
        radii and strict 25 mm gap. A corner test only proves infeasibility;
        acceptance still checks every actual candidate against ALL earlier
        objects, covering all six pairs before any actor is created.
        """
        for _ in range(max_layout_attempts):
            tray_pose = rand_pose(
                xlim=[-0.015, 0.015],
                ylim=[-0.035, -0.005],
                qpos=self.ASSET_SPECS["tray"]["stable_q"],
                rotate_rand=True,
                rotate_lim=[0.0, 0.0, 0.06],
            )
            poses = {"tray": tray_pose}
            occupied = [(tray_pose.p[:2].copy(), 0.19)]
            for name, xlim, ylim in (
                ("bottle", [-0.29, -0.21], [-0.15, -0.04]),
                ("cup", [0.21, 0.29], [-0.15, -0.04]),
                ("block", [-0.055, 0.055], [0.19, 0.27]),
            ):
                pose = self._sample_reachable_pose(name, xlim, ylim, occupied)
                if pose is None:
                    break
                poses[name] = pose
                radius = float(np.linalg.norm(self.ASSET_SPECS[name]["footprint_half_extents"]))
                occupied.append((pose.p[:2].copy(), radius))
            else:
                return poses
        raise RuntimeError(
            f"could not sample a collision-free complete tray layout in {max_layout_attempts} attempts"
        )

    def _sample_reachable_pose(self, name, xlim, ylim, occupied, max_attempts=50):
        spec = self.ASSET_SPECS[name]
        radius = float(np.linalg.norm(spec["footprint_half_extents"]))
        corners = np.array([[x, y] for x in xlim for y in ylim])
        # Distance to a fixed center attains its rectangle maximum at a corner.
        # If even that maximum fails one obstacle, no candidate can succeed.
        if any(
            np.max(np.linalg.norm(corners - center, axis=1)) <= radius + other_radius + 0.025
            for center, other_radius in occupied
        ):
            return None
        for _ in range(max_attempts):
            pose = rand_pose(
                xlim=xlim,
                ylim=ylim,
                qpos=spec["stable_q"],
                rotate_rand=False,
            )
            if all(
                np.linalg.norm(pose.p[:2] - center) > radius + other_radius + 0.025
                for center, other_radius in occupied
            ):
                return pose
        return None

    def _create_reachable_actor(self, name, xlim, ylim, occupied, max_attempts=50):
        # Retain the old helper's return and occupied-list update contract.
        pose = self._sample_reachable_pose(name, xlim, ylim, occupied, max_attempts)
        if pose is None:
            raise RuntimeError(f"could not sample a collision-free {name} pose in {max_attempts} attempts")
        spec = self.ASSET_SPECS[name]
        actor = create_actor(
            scene=self, pose=pose, modelname=spec["modelname"],
            model_id=spec["model_id"], convex=True, is_static=False,
        )
        if actor is None:
            raise RuntimeError(f"failed to load verified asset {spec['modelname']}")
        occupied.append((pose.p[:2].copy(), float(np.linalg.norm(spec["footprint_half_extents"]))))
        return actor

    @staticmethod
    def _surface_transform(actor_pose, surface_z):
        actor_matrix = actor_pose.to_transformation_matrix()
        transform = np.eye(4)
        transform[:3, 0] = actor_matrix[:3, 0]
        transform[:3, 1] = actor_matrix[:3, 2]
        transform[:3, 2] = -actor_matrix[:3, 1]
        transform[:3, 3] = actor_pose.p
        transform[2, 3] = surface_z
        return transform

    @staticmethod
    def _footprint_transform(actor_pose):
        actor_matrix = actor_pose.to_transformation_matrix()
        transform = np.eye(4)
        transform[:3, 0] = actor_matrix[:3, 2]
        transform[:3, 1] = actor_matrix[:3, 0]
        transform[:3, 2] = actor_matrix[:3, 1]
        transform[:3, 3] = actor_pose.p
        return transform

    def _refresh_tray_regions(self):
        surface_points = [
            self.tray.get_functional_point(index, "pose").p
            for index in (0, 1)
        ]
        self.tray_surface_z = float(np.mean([point[2] for point in surface_points]))
        tray_transform = self._surface_transform(self.tray.get_pose(), self.tray_surface_z)
        object_extents = {
            "left": np.asarray(self.ASSET_SPECS["bottle"]["footprint_half_extents"]),
            "center": np.asarray(self.ASSET_SPECS["block"]["footprint_half_extents"]),
            "right": np.asarray(self.ASSET_SPECS["cup"]["footprint_half_extents"]),
        }
        self.tray_regions = compute_tray_regions(
            tray_transform,
            self.ASSET_SPECS["tray"]["inner_half_extents"],
            object_extents,
            gap=0.012,
            clearance=0.006,
        )

    def _target_pose(self, region_name, object_name):
        region = self.tray_regions[region_name]
        return sapien.Pose(
            [region.world_center[0], region.world_center[1], self.tray_surface_z],
            self.ASSET_SPECS[object_name]["stable_q"],
        )

    def _arm_gripper_names(self, arm_tag):
        canonical = ArmTag(arm_tag).canonical
        if canonical == "arm_0":
            joints = self.robot.left_gripper
        elif canonical == "arm_1":
            joints = self.robot.right_gripper
        else:
            joints = self.robot.third_gripper
        return {joint[0].child_link.get_name() for joint in joints}

    def _actor_contacts_arm_gripper(self, actor, arm_tag):
        side = {"arm_0": "left", "arm_1": "right", "arm_2": "third"}[ArmTag(arm_tag).canonical]
        fingers = [joint[0].child_link.entity for joint in getattr(self.robot, side + "_gripper")]
        for contact in self.scene.get_contacts():
            first, second = (body.entity for body in contact.bodies)
            # Separate robot bodies can have identical link names.
            if ((first is actor.actor and any(second is finger for finger in fingers))
                    or (second is actor.actor and any(first is finger for finger in fingers))):
                return True
        return False

    def _verify_grasp_motion(self, actor, arm_tag, start_position):
        displacement = np.linalg.norm(actor.get_pose().p - start_position)
        return bool(
            self.plan_success
            and displacement > 0.025
            and self._actor_contacts_arm_gripper(actor, arm_tag)
        )

    def _grasp_block_with_arm_2(self, arm_tag):
        pose = self.block.get_pose()
        grasp_z = pose.p[2] + self.ASSET_SPECS["block"]["height"] * 0.72
        quaternion = GRASP_DIRECTION_DIC["top_down"]
        pre_pose = pose.p.tolist()
        pre_pose[2] = grasp_z + 0.10
        pre_pose += quaternion
        grasp_pose = pose.p.tolist()
        grasp_pose[2] = grasp_z
        grasp_pose += quaternion
        return arm_tag, [
            Action(arm_tag, "open", target_gripper_pos=1.0),
            Action(arm_tag, "move", target_pose=pre_pose),
            Action(
                arm_tag,
                "move",
                target_pose=grasp_pose,
                constraint_pose=[1, 1, 1, 0, 0, 0],
            ),
            Action(arm_tag, "close", target_gripper_pos=0.0),
        ]

    def _settle(self, steps=80):
        for _ in range(steps):
            self._step_scene()

    def _actor_in_region(self, actor, object_name, region_name):
        actor_transform = self._footprint_transform(actor.get_pose())
        return footprint_in_region(
            actor_transform,
            self.ASSET_SPECS[object_name]["footprint_half_extents"],
            self.tray_regions[region_name],
            tolerance=0.002,
        )

    def _actor_upright_on_surface(self, actor):
        pose = actor.get_pose()
        rotation = pose.to_transformation_matrix()[:3, :3]
        vertical_axis = rotation[:, 1]
        return bool(
            np.dot(vertical_axis, [0.0, 0.0, 1.0]) > 0.94
            and abs(pose.p[2] - self.tray_surface_z) < 0.025
        )

    def _update_motion_evidence(self):
        # Compatibility entry point; planned paths are not physical evidence.
        self._update_success_tracking()

    @staticmethod
    def _pose_rotation_distance(first, second):
        q1, q2 = np.asarray(first.q, dtype=float), np.asarray(second.q, dtype=float)
        dot = np.dot(q1, q2) / (np.linalg.norm(q1) * np.linalg.norm(q2))
        return float(2 * np.arccos(np.clip(abs(dot), 0, 1)))

    def _update_success_tracking(self):
        if not getattr(self, "_success_tracking_ready", False) or self._sim_step == self._success_last_step:
            return
        dt = self._sim_time - self._success_last_time
        self._success_last_step = self._sim_step
        self._success_last_time = self._sim_time
        poses, valid = [], True
        for i, (name, region, side, grasped, placed) in enumerate(self._SUCCESS_ROLES):
            actor = getattr(self, name)
            pose = deepcopy(actor.get_pose())
            poses.append(pose)
            joints = np.asarray(getattr(self.robot, f"get_{side}_arm_real_jointState")()[:-1], dtype=float)
            self._success_joint_min[i] = np.minimum(self._success_joint_min[i], joints)
            self._success_joint_max[i] = np.maximum(self._success_joint_max[i], joints)
            self.arm_motion_valid[f"arm_{i}"] = bool(np.max(self._success_joint_max[i] - self._success_joint_min[i]) > 1e-3)
            contacts = [self._actor_contacts_arm_gripper(actor, f"arm_{j}") for j in range(3)]
            opened = getattr(self.robot, f"is_{side}_gripper_open")()
            if contacts[i] and not opened:
                if self._grasp_contact_start[i] is None:
                    self._grasp_contact_start[i] = pose.p.copy()
                if pose.p[2] - self._grasp_contact_start[i][2] > 0.025 and self.arm_motion_valid[f"arm_{i}"]:
                    setattr(self, grasped, True)
            else:
                self._grasp_contact_start[i] = None
            in_place = bool(getattr(self, grasped) and self._actor_in_region(actor, name, region)
                            and self._actor_upright_on_surface(actor) and opened and not any(contacts))
            setattr(self, placed, in_place)
            previous = self._success_previous_poses[i]
            quiet = bool(dt > 0 and np.linalg.norm(pose.p - previous.p) / dt < 0.01
                         and self._pose_rotation_distance(pose, previous) / dt < 0.1)
            valid = valid and in_place and self.arm_motion_valid[f"arm_{i}"] and quiet
        self._success_previous_poses = poses
        if not valid:
            self.stable_observation_count = 0
            self._stable_since = None
            self._last_stable_poses = None
        else:
            # Bound drift against the start of the entire dwell, not only the
            # preceding frame (which would accept slow continuous sliding).
            within_anchor = self._last_stable_poses is not None and all(
                np.linalg.norm(p.p - anchor.p) < 0.0015
                and self._pose_rotation_distance(p, anchor) < 0.02
                for p, anchor in zip(poses, self._last_stable_poses))
            if not within_anchor:
                self._last_stable_poses = deepcopy(poses)
                self._stable_since = self._sim_time
                self.stable_observation_count = 1
            else:
                self.stable_observation_count += 1
        self._success_candidate = bool(valid and self._stable_since is not None
            and self._sim_time - self._stable_since >= self.SUCCESS_STABLE_SECONDS - 1e-9)

    def _place_and_retreat(self, actor, object_name, region_name, arm_tag):
        self.move(
            self.place_actor(
                actor,
                arm_tag=arm_tag,
                target_pose=self._target_pose(region_name, object_name),
                functional_point_id=None,
                pre_dis=0.10,
                dis=0.004,
                constrain="free",
                pre_dis_axis=[0.0, 1.0, 0.0],
            )
        )
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.08))
        self._settle()

    def play_once(self):
        arm_0 = ArmTag("arm_0")
        arm_1 = ArmTag("arm_1")
        arm_2 = ArmTag("arm_2")

        self.move(self.grasp_actor(self.bottle, arm_tag=arm_0, pre_grasp_dis=0.09))
        self.move(self.move_by_displacement(arm_tag=arm_0, z=0.09))
        self._place_and_retreat(self.bottle, "bottle", "left", arm_0)

        self.move(
            self.grasp_actor(
                self.cup,
                arm_tag=arm_1,
                pre_grasp_dis=0.09,
                contact_point_id=0,
            )
        )
        self.move(self.move_by_displacement(arm_tag=arm_1, z=0.09))
        self._place_and_retreat(self.cup, "cup", "right", arm_1)

        self.move(self._grasp_block_with_arm_2(arm_2))
        self.move(self.move_by_displacement(arm_tag=arm_2, z=0.09))
        self._place_and_retreat(self.block, "block", "center", arm_2)

        self.move(
            self.back_to_origin(arm_0),
            self.back_to_origin(arm_1),
            self.back_to_origin(arm_2),
        )
        self._settle(120)
        self._update_motion_evidence()
        for _ in range(6):
            self._settle(20)
            self.check_success()

        self.info["info"] = {
            "{A}": "001_bottle/base13",
            "{B}": "021_cup/base0",
            "{C}": "086_woodenblock/base3",
            "{D}": "008_tray/base3",
            "{a}": "left Aloha",
            "{b}": "right Aloha",
            "{c}": "opposite Piper",
        }
        return self.info

    def check_success(self):
        if self._success_latched:
            return True
        # Pure query of physical history. Expert collection independently checks
        # plan_success; an old planning failure must not veto a recovered policy.
        if getattr(self, "_success_candidate", False):
            self._success_latched = True
        return self._success_latched
