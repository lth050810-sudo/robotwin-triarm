import os
import tempfile
import yaml
from copy import deepcopy

import numpy as np
import sapien.core as sapien
import transforms3d as t3d

import envs._GLOBAL_CONFIGS as CONFIGS
from .planner import CuroboPlanner, MplibPlanner
from .robot import Robot


class TriArmRobot(Robot):
    """Three independent Panda articulations with a shared arm API."""

    def _initialize_arm_pose(self, side, positions):
        """Apply a fresh articulation's configured state before any physics step.

        This is not a runtime reset/escape command. Validate all joints before
        writing anything, preserve non-arm qpos, and keep home targets identical.
        """
        if getattr(self, "_" + side + "_initial_pose_applied"):
            raise RuntimeError("Arm initial pose has already been applied")
        names = getattr(self, side + "_arm_joints_name")
        if (not isinstance(positions, (list, tuple)) or len(positions) != len(names)
                or any(type(v) not in (int, float) or not np.isfinite(v) for v in positions)):
            raise ValueError("Invalid initial_arm_qpos")
        if not names or len(set(names)) != len(names):
            raise ValueError("Invalid arm joint names")
        desired = np.asarray(positions, dtype=float)
        if not np.array_equal(desired, np.asarray(getattr(self, side + "_homestate"), dtype=float)):
            raise ValueError("Initial arm state and home target must match")
        joints = list(getattr(self, side + "_entity").get_active_joints())
        active_names = [joint.get_name() for joint in joints]
        if len(set(active_names)) != len(active_names) or not set(names).issubset(active_names):
            raise ValueError("Missing or duplicate arm active-joint mapping")
        qpos = np.array(getattr(self, side + "_entity").get_qpos(), dtype=float, copy=True)
        if qpos.shape != (len(joints),) or not np.isfinite(qpos).all():
            raise ValueError("Invalid initial articulation state")
        selected = []
        for name, target in zip(names, desired):
            index = active_names.index(name)
            limits = np.asarray(joints[index].get_limits(), dtype=float)
            if (limits.shape != (1, 2) or not np.isfinite(limits).all()
                    or not limits[0, 0] <= target <= limits[0, 1]):
                raise ValueError(f"Initial arm joint outside limits: {name}")
            qpos[index] = target
            selected.append((joints[index], target))
        getattr(self, side + "_entity").set_qpos(qpos)
        for joint, target in selected:
            joint.set_drive_target(float(target))
            joint.set_drive_velocity_target(0.)
        setattr(self, "_" + side + "_initial_pose_applied", True)

    def _initialize_gripper_open(self, side):
        """Initialize a fresh gripper before physics, never as a runtime reset."""
        if getattr(self, "_" + side + "_initial_gripper_applied"):
            raise RuntimeError("Gripper initial state has already been applied")
        scale = getattr(self, side + "_gripper_scale")
        if (not isinstance(scale, (list, tuple)) or len(scale) != 2
                or any(type(v) not in (int, float) or not np.isfinite(v) for v in scale)
                or scale[0] == scale[1]):
            raise ValueError("Invalid gripper scale")
        config = getattr(self, side + "_gripper_name")
        configured = [(config["base"], 1., 0.), *config["mimic"]]
        joints = list(getattr(self, side + "_entity").get_active_joints())
        active_names = [joint.get_name() for joint in joints]
        if len(set(active_names)) != len(active_names):
            raise ValueError("Duplicate arm active-joint mapping")
        qpos = np.array(getattr(self, side + "_entity").get_qpos(), dtype=float, copy=True)
        if qpos.shape != (len(joints),) or not np.isfinite(qpos).all():
            raise ValueError("Invalid initial articulation state")
        selected = []
        seen = set()
        for name, multiplier, offset in configured:
            if (name not in active_names or name in seen or name in getattr(self, side + "_arm_joints_name")
                    or any(type(v) not in (int, float) or not np.isfinite(v)
                           for v in (multiplier, offset))):
                raise ValueError("Invalid gripper joint mapping")
            seen.add(name)
            index = active_names.index(name)
            target = scale[1] * multiplier + offset
            limits = np.asarray(joints[index].get_limits())
            if (not np.isfinite(target) or limits.shape != (1, 2)
                    or not np.issubdtype(limits.dtype, np.floating) or not np.isfinite(limits).all()):
                raise ValueError(f"Invalid initial gripper target or limits: {name}")
            # Compare and write in the simulator's scalar precision. For example,
            # float32(.04) is the URDF .04 endpoint, not an out-of-limit target.
            # No tolerance is added and no joint limit is changed.
            with np.errstate(over="ignore", invalid="ignore"):
                target = float(np.asarray(target, dtype=limits.dtype))
            if not np.isfinite(target) or not limits[0, 0] <= target <= limits[0, 1]:
                raise ValueError(f"Initial gripper joint outside limits: {name}")
            qpos[index] = target
            selected.append((joints[index], target))
        # Validate the complete mapping before changing measured state or drives.
        getattr(self, side + "_entity").set_qpos(qpos)
        for joint, target in selected:
            joint.set_drive_target(float(target))
            joint.set_drive_velocity_target(0.)
        setattr(self, side + "_gripper_val", 1.0)
        setattr(self, "_" + side + "_initial_gripper_applied", True)

    def _initialize_third_arm_pose(self, positions):
        self._initialize_arm_pose("third", positions)

    def _initialize_third_gripper_open(self):
        self._initialize_gripper_open("third")

    def __init__(self, scene, need_topp=False, **kwargs):
        # Each instance owns its resolved planner file; assets and concurrent
        # environments are never overwritten. TemporaryDirectory cleans up on
        # object disposal and the exception path cleans up immediately.
        self._planner_directory = tempfile.TemporaryDirectory(prefix="robotwin-panda-")
        try:
            configs = [deepcopy(kwargs[side + "_embodiment_config"])
                       for side in ("left", "right", "third")]
            self.panda_planner_precision=deepcopy(configs[0]['planner_precision'])
            if any(c['planner_precision']!=self.panda_planner_precision for c in configs[1:]):
                raise ValueError('Three Panda bodies require the same goal precision')
            planner = configs[0]["curobo_config"]
            if any(c["curobo_config"] != planner for c in configs[1:]):
                raise ValueError("Three Panda bodies require the same planner model")
            planner_path = os.path.join(self._planner_directory.name, "curobo.yml")
            with open(planner_path, "w", encoding="utf-8") as stream:
                yaml.safe_dump(planner, stream)
            for side, config in zip(("left", "right", "third"), configs):
                config["curobo_yml_path"] = planner_path
                kwargs[side + "_embodiment_config"] = config
            super().__init__(scene=scene, need_topp=need_topp, **kwargs)
            for side in ("left", "right"):
                setattr(self, "_" + side + "_initial_pose_applied", False)
                setattr(self, "_" + side + "_initial_gripper_applied", False)
                self._initialize_arm_pose(side, kwargs[side + "_embodiment_config"]["initial_arm_qpos"])
                self._initialize_gripper_open(side)
            self._load_third_robot(scene, **kwargs)
        except BaseException:
            self._planner_directory.cleanup()
            raise

    def _load_third_robot(self, scene, **kwargs):
        config = kwargs["third_embodiment_config"]
        robot_file = kwargs["third_robot_file"]
        slot = int(kwargs.get("third_arm_slot", 0))

        self.third_arm_id = kwargs.get(
            "third_arm_id", "arm_2"
        )

        self.third_urdf_path = os.path.join(
            robot_file,
            config["urdf_path"],
        )

        self.third_srdf_path = config.get("srdf_path")
        if self.third_srdf_path is not None:
            self.third_srdf_path = os.path.join(
                robot_file,
                self.third_srdf_path,
            )

        self.third_move_group = config["move_group"][slot]
        self.third_ee_name = config["ee_joints"][slot]
        self.third_arm_joints_name = config[
            "arm_joints_name"
        ][slot]
        self.third_gripper_name = config["gripper_name"][slot]
        self.third_planner_type = config.get("planner", "mplib_RRT")
        self.third_curobo_yml_path = config.get("curobo_yml_path", os.path.join(robot_file, "curobo.yml"))
        self.third_delta_matrix = np.asarray(
            config.get("delta_matrix", np.eye(3)), dtype=float
        )
        self.third_inv_delta_matrix = np.linalg.inv(self.third_delta_matrix)
        self.third_global_trans_matrix = np.asarray(
            config.get("global_trans_matrix", np.eye(3)), dtype=float
        )
        self.third_rotate_lim = config.get("rotate_lim", [0, 0])
        directions = config.get("grasp_perfect_direction", ["front_right"])
        self.third_perfect_direction = directions[min(slot, len(directions) - 1)]

        home_states = config.get("homestate")
        if home_states:
            self.third_homestate = home_states[slot]
        else:
            self.third_homestate = [
                0.0
                for _ in self.third_arm_joints_name
            ]

        self.third_joint_stiffness = config.get(
            "joint_stiffness", 1000
        )
        self.third_joint_damping = config.get(
            "joint_damping", 200
        )
        self.third_gripper_stiffness = config.get(
            "gripper_stiffness", 1000
        )
        self.third_gripper_damping = config.get(
            "gripper_damping", 200
        )

        self.third_gripper_scale = config.get(
            "gripper_scale", [-0.01, 0.04]
        )
        self.third_gripper_bias = config.get(
            "gripper_bias", 0.12
        )
        self.third_gripper_val = 1.0

        robot_pose = config["robot_pose"][0]
        self.third_entity_origin_pose = sapien.Pose(
            robot_pose[:3],
            robot_pose[-4:],
        )

        loader = scene.create_urdf_loader()
        loader.fix_root_link = True

        self.third_entity = loader.load(
            self.third_urdf_path
        )
        if self.third_entity is None:
            raise RuntimeError(
                f"Failed to load third robot: "
                f"{self.third_urdf_path}"
            )

        self.third_entity.set_root_pose(
            self.third_entity_origin_pose
        )
        self._third_initial_pose_applied = False
        if "initial_arm_qpos" in config:
            self._initialize_third_arm_pose(config["initial_arm_qpos"])
        self._third_initial_gripper_applied = False
        self._initialize_third_gripper_open()

    @staticmethod
    def _is_third(arm_tag):
        return getattr(arm_tag, "canonical", str(arm_tag)) == "arm_2"

    def set_planner(self, scene=None):
        from .panda_planner_world import table_world
        # Three identical assets still require independent base-frame worlds.
        # The original dual-arm Robot.set_planner path is unchanged.
        self.communication_flag=False
        for side in ('left','right','third'):
            entity=getattr(self,side+'_entity');root=entity.get_root_pose()
            planner=CuroboPlanner(root,getattr(self,side+'_arm_joints_name'),
                [joint.get_name() for joint in entity.get_active_joints()],
                yml_path=os.path.join(CONFIGS.ROOT_PATH,getattr(self,side+'_curobo_yml_path')),
                world_config=table_world(scene,root.to_transformation_matrix()),
                goal_precision=self.panda_planner_precision)
            setattr(self,side+'_planner',planner)
            if self.need_topp:
                setattr(self,side+'_mplib_planner',MplibPlanner(
                    getattr(self,side+'_urdf_path'),getattr(self,side+'_srdf_path'),
                    getattr(self,side+'_move_group'),root,entity,
                    getattr(self,side+'_planner_type'),scene))

    def init_joints(self):
        super().init_joints()
        self.left_gripper_val = self.right_gripper_val = 1.0

        self.third_active_joints = (
            self.third_entity.get_active_joints()
        )

        self.third_ee = (
            self.third_entity.find_joint_by_name(
                self.third_ee_name
            )
        )

        self.third_arm_joints = [
            self.third_entity.find_joint_by_name(name)
            for name in self.third_arm_joints_name
        ]

        missing_arm_joints = [
            name
            for name, joint in zip(
                self.third_arm_joints_name,
                self.third_arm_joints,
            )
            if joint is None
        ]
        if missing_arm_joints:
            raise ValueError(
                f"Missing third-arm joints: "
                f"{missing_arm_joints}"
            )

        gripper_config = self.third_gripper_name

        self.third_gripper = [
            (
                self.third_entity.find_joint_by_name(
                    gripper_config["base"]
                ),
                1.0,
                0.0,
            )
        ]

        for name, multiplier, offset in gripper_config[
            "mimic"
        ]:
            self.third_gripper.append(
                (
                    self.third_entity.find_joint_by_name(name),
                    multiplier,
                    offset,
                )
            )

        missing_gripper_joints = [
            name
            for name, joint in [
                (gripper_config["base"], self.third_gripper[0][0]),
                *[
                    (item[0], configured[0])
                    for item, configured in zip(
                        gripper_config["mimic"], self.third_gripper[1:]
                    )
                ],
            ]
            if joint is None
        ]
        if missing_gripper_joints:
            raise ValueError(f"Missing third-arm gripper joints: {missing_gripper_joints}")

        for joint, _, _ in self.third_gripper:
            child_name = joint.child_link.get_name()
            if child_name not in self.gripper_name:
                self.gripper_name.append(child_name)

        self.third_camera = (
            self.third_entity.find_link_by_name("camera")
        )
        if self.third_camera is None:
            self.third_camera = (
                self.third_entity.get_links()[0]
            )

        for joint in self.third_arm_joints:
            joint.set_drive_property(
                stiffness=self.third_joint_stiffness,
                damping=self.third_joint_damping,
            )

        for joint, _, _ in self.third_gripper:
            if joint is None:
                continue
            joint.set_drive_property(
                stiffness=self.third_gripper_stiffness,
                damping=self.third_gripper_damping,
            )

    def move_to_homestate(self):
        super().move_to_homestate()

        for joint, target in zip(
            self.third_arm_joints,
            self.third_homestate,
        ):
            joint.set_drive_target(target)

        open_value = self.third_gripper_scale[1]

        for joint, multiplier, offset in self.third_gripper:
            if joint is None:
                continue

            joint.set_drive_target(
                open_value * multiplier + offset
            )
        self.third_gripper_val = 1.0
        self.stop_motion()

    def apply_passive_forces(self):
        """Refresh gravity/Coriolis compensation, including arms that are idle."""
        seen = set()
        for entity in (self.left_entity, self.right_entity, self.third_entity):
            if id(entity) not in seen:
                self._entity_qf(entity)
                seen.add(id(entity))

    def stop_motion(self):
        """Keep position targets but remove residual feed-forward velocities."""
        for side in ("left", "right", "third"):
            for joint in getattr(self, side + "_arm_joints"):
                joint.set_drive_velocity_target(0.0)
            for joint, _, _ in getattr(self, side + "_gripper"):
                joint.set_drive_velocity_target(0.0)

    def get_gripper_feedback(self, arm_tag):
        return self._gripper_value(arm_tag, measured=True)

    def get_gripper_target(self, arm_tag):
        """Normalized applied drive target (may differ from requested cache)."""
        return self._gripper_value(arm_tag, measured=False)

    def _gripper_value(self, arm_tag, measured):
        canonical = getattr(arm_tag, "canonical", str(arm_tag))
        side = {"left": "left", "arm_0": "left", "right": "right",
                "arm_1": "right", "arm_2": "third"}[canonical]
        entity = getattr(self, side + "_entity")
        joint, multiplier, offset = getattr(self, side + "_gripper")[0]
        value = (entity.get_qpos()[entity.get_active_joints().index(joint)]
                 if measured else joint.get_drive_target()[0])
        physical = (value - offset) / multiplier
        low, high = getattr(self, side + "_gripper_scale")
        return float(np.clip((physical - low) / (high - low), 0, 1))

    def get_left_arm_real_jointState(self):
        values = super().get_left_arm_real_jointState()
        values[-1] = self.get_gripper_feedback("left")
        return values

    def get_right_arm_real_jointState(self):
        values = super().get_right_arm_real_jointState()
        values[-1] = self.get_gripper_feedback("right")
        return values

    def is_left_gripper_open(self):
        return self.get_gripper_feedback("left") > 0.8

    def is_right_gripper_open(self):
        return self.get_gripper_feedback("right") > 0.8

    def is_left_gripper_open_half(self):
        return self.get_gripper_feedback("left") > 0.45

    def is_right_gripper_open_half(self):
        return self.get_gripper_feedback("right") > 0.45

    def is_left_gripper_close(self):
        return self.get_gripper_feedback("left") < 0.2

    def is_right_gripper_close(self):
        return self.get_gripper_feedback("right") < 0.2

    def set_origin_endpose(self):
        super().set_origin_endpose()
        self.third_original_pose = self.get_third_ee_pose()

    def get_grasp_perfect_direction(self, arm_tag):
        if self._is_third(arm_tag):
            return self.third_perfect_direction
        return super().get_grasp_perfect_direction(arm_tag)

    def create_target_pose_list(self, origin_pose, center_pose, arm_tag=None):
        if not self._is_third(arm_tag):
            return super().create_target_pose_list(origin_pose, center_pose, arm_tag)
        old_left_limit = self.left_rotate_lim
        try:
            self.left_rotate_lim = self.third_rotate_lim
            return super().create_target_pose_list(origin_pose, center_pose, "left")
        finally:
            self.left_rotate_lim = old_left_limit

    def get_constraint_pose(self, ori_vec, arm_tag=None):
        if not self._is_third(arm_tag):
            return super().get_constraint_pose(ori_vec, arm_tag)
        return ori_vec[:3] + (
            np.asarray(ori_vec[-3:]) @ np.linalg.inv(self.third_inv_delta_matrix)
        ).tolist()

    def _trans_from_gripper_to_endlink(self, target_pose, arm_tag=None):
        if not self._is_third(arm_tag):
            return super()._trans_from_gripper_to_endlink(target_pose, arm_tag)
        target_pose_arr = np.asarray(target_pose, dtype=float)
        position = target_pose_arr[:3].copy()
        rotation = t3d.quaternions.quat2mat(target_pose_arr[-4:])
        position += rotation @ np.asarray([0.12 - self.third_gripper_bias, 0, 0])
        rotation = rotation @ self.third_inv_delta_matrix
        return sapien.Pose(position, t3d.quaternions.mat2quat(rotation))

    def third_plan_path(
        self,
        target_pose,
        constraint_pose=None,
        use_point_cloud=False,
        use_attach=False,
        last_qpos=None,
    ):
        if constraint_pose is not None:
            constraint_pose = self.get_constraint_pose(constraint_pose, "arm_2")
        qpos = self.third_entity.get_qpos() if last_qpos is None else deepcopy(last_qpos)
        target = self._trans_from_gripper_to_endlink(target_pose, "arm_2")
        return self.third_planner.plan_path(
            qpos,
            target,
            constraint_pose=constraint_pose,
            arms_tag="arm_2",
        )

    def third_plan_multi_path(
        self,
        target_lst,
        constraint_pose=None,
        use_point_cloud=False,
        use_attach=False,
        last_qpos=None,
    ):
        if constraint_pose is not None:
            constraint_pose = self.get_constraint_pose(constraint_pose, "arm_2")
        qpos = self.third_entity.get_qpos() if last_qpos is None else deepcopy(last_qpos)
        targets = [
            self._trans_from_gripper_to_endlink(target, "arm_2")
            for target in deepcopy(target_lst)
        ]
        return self.third_planner.plan_batch(
            qpos,
            targets,
            constraint_pose=constraint_pose,
            arms_tag="arm_2",
        )

    def third_plan_grippers(self, now_val, target_val):
        return self.third_planner.plan_grippers(now_val, target_val)

    def update_world_pcd(self, world_pcd):
        super().update_world_pcd(world_pcd)
        try:
            self.third_planner.update_point_cloud(world_pcd, resolution=0.02)
        except Exception as exc:
            print(f"Update third-arm pointcloud wrong: {exc}")

    def get_third_arm_jointState(self):
        values = [float(joint.get_drive_target()[0]) for joint in self.third_arm_joints]
        values.append(self.get_third_gripper_val())
        return values

    def get_third_arm_real_jointState(self):
        qpos = self.third_entity.get_qpos()
        active = self.third_entity.get_active_joints()
        values = [float(qpos[active.index(joint)]) for joint in self.third_arm_joints]
        values.append(self.get_gripper_feedback("arm_2"))
        return values

    def get_third_gripper_val(self):
        return float(self.third_gripper_val)

    def is_third_gripper_open(self):
        return self.get_gripper_feedback("arm_2") > 0.8

    def is_third_gripper_open_half(self):
        return self.get_gripper_feedback("arm_2") > 0.45

    def is_third_gripper_close(self):
        return self.get_gripper_feedback("arm_2") < 0.2

    def _trans_endpose(self, arm_tag=None, is_endpose=False):
        if not self._is_third(arm_tag):
            return super()._trans_endpose(arm_tag, is_endpose)
        ee_pose = self.third_ee.global_pose
        endpose = np.eye(4)
        endpose[:3, :3] = (
            t3d.quaternions.quat2mat(ee_pose.q)
            @ self.third_global_trans_matrix
            @ self.third_delta_matrix
        )
        distance = self.third_gripper_bias - (0 if is_endpose else 0.12)
        endpose[:3, 3] = ee_pose.p + endpose[:3, :3] @ np.asarray([distance, 0, 0])
        return endpose[:3, 3].tolist() + t3d.quaternions.mat2quat(endpose[:3, :3]).tolist()

    def get_third_ee_pose(self):
        return self._trans_endpose("arm_2", is_endpose=False)

    def get_third_tcp_pose(self):
        return self._trans_endpose("arm_2", is_endpose=True)

    def set_arm_joints(self, target_position, target_velocity, arm_tag):
        if not self._is_third(arm_tag):
            return super().set_arm_joints(target_position, target_velocity, arm_tag)
        expected = (len(self.third_arm_joints),)
        target_position = np.asarray(target_position, dtype=float)
        target_velocity = np.asarray(target_velocity, dtype=float)
        if (target_position.shape != expected or target_velocity.shape != expected
                or not np.isfinite(target_position).all() or not np.isfinite(target_velocity).all()):
            raise ValueError(f"arm_2 requires finite position and velocity vectors of shape {expected}")
        self._entity_qf(self.third_entity)
        for joint, position, velocity in zip(
            self.third_arm_joints, target_position, target_velocity
        ):
            joint.set_drive_target(position)
            joint.set_drive_velocity_target(velocity)

    def _third_target_gripper_val(self):
        """Applied drive target, not measured feedback; used only for command ramping."""
        return self.get_gripper_target("arm_2")

    def set_gripper(self, gripper_val, arm_tag, gripper_eps=0.1):
        if not np.isfinite(gripper_val) or not np.isfinite(gripper_eps):
            raise ValueError("Gripper command and epsilon must be finite")
        if not self._is_third(arm_tag):
            return super().set_gripper(gripper_val, arm_tag, gripper_eps)
        self._entity_qf(self.third_entity)
        gripper_val = float(np.clip(gripper_val, 0, 1))
        self.third_gripper_val = gripper_val
        real_value = self._third_target_gripper_val()
        if (
            gripper_eps > 0 and gripper_val - real_value > gripper_eps
        ) or (
            gripper_eps < 0 and gripper_val - real_value < gripper_eps
        ):
            gripper_val = real_value + gripper_eps
        physical = self.third_gripper_scale[0] + gripper_val * (
            self.third_gripper_scale[1] - self.third_gripper_scale[0]
        )
        for joint, multiplier, offset in self.third_gripper:
            drive_target = physical * multiplier + offset
            velocity = np.clip(drive_target - joint.drive_target, -1.0, 1.0) * 0.05
            joint.set_drive_target(drive_target)
            joint.set_drive_velocity_target(velocity)
