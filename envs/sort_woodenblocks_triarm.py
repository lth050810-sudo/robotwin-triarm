"""Sorting task environment; generated expert remains a separate artifact.

Uses the existing, unverified 50 mm grasp candidate without changing the asset.
Successful generation does not certify grasp geometry, reachability or safety.
"""
import numpy as np
import sapien
import transforms3d as t3d
import json
from pathlib import Path
from . import _GLOBAL_CONFIGS as CONFIGS
from ._base_task import Base_Task
from .utils import create_actor, create_box, ArmTag, transforms


class sort_woodenblocks_triarm(Base_Task):
    BLOCKS = ('block_0', 'block_1', 'block_2')
    STARTS = ((-.24, .10), (.24, .10), (0., .02))
    GOALS = ((-.24, -.15), (.24, -.15), (0., .23))
    UPRIGHT = (.5, .5, .5, .5)
    # Conservatively rounded collision bounds of unchanged variant 3, in metres.
    LOCAL_MIN = np.array([-.07535, -.000947, -.01904])
    LOCAL_MAX = np.array([.07536, .05130, .01886])
    SURFACE_Z = .742  # table .740 + a 2 mm target pad
    ORIGIN_Z = .7429469973156229
    ZONE_HALF = np.array([.12, .10])
    SUCCESS_STABLE_SECONDS = .4

    def setup_demo(self, **kwargs):
        if kwargs.get('robot_metadata',{}).get('embodiment')=='franka_panda_triarm':
            raise NotImplementedError('This task is not migrated to Panda; use stack_blocks_triarm')
        if kwargs.get('robot_mode') != 'tri_arm':
            raise ValueError('sort_woodenblocks_triarm requires tri_arm')
        self._sort_ready = False
        self._sort_success = False
        self._triarm_contact = None
        self._contact_profile=json.loads((Path(__file__).resolve().parents[1]/'env_cfg/triarm_woodenblock_contact.json').read_text(encoding='utf-8'))
        super()._init_task_env_(**kwargs)
        self.info['info'] = {'{A}': 'triarm_woodenblock_annotated/base3'}
        self._sort_last_time = None
        self._sort_last_step = None
        self._sort_previous = None
        self._sort_stable_since = None
        self._sort_ready = True
        from .robot.triarm_contact import ContactController
        self._triarm_contact=ContactController(self,self._contact_profile)

    def _make_scene_config(self):
        profile=self._contact_profile
        if (profile.get('version')!='panda-contact-v1' or
                profile.get('scene_physics')!={'enable_pcm':False,'enable_tgs':True}):
            raise ValueError('Unsupported woodenblock contact scene configuration')
        config=super()._make_scene_config()
        # Full contact manifolds avoid the observed cached-contact force jumps
        # on this task's meshes. This is a scene setting, not collision filtering.
        config.enable_pcm=False
        config.enable_tgs=True
        return config

    def third_move_to_pose(self,pose,constraint_pose=None,use_point_cloud=False,use_attach=False,save_freq=-1):
        contact=getattr(self,'_triarm_contact',None)
        if (constraint_pose is None and contact is not None and
                any(e['side']=='third' and e['record'].state=='HELD' for e in contact.active_entries())):
            # Keep the held block's orientation along the planned path, rather
            # than merely matching it at the end of an unconstrained lift.
            constraint_pose=[1,1,1,0,0,0]
        return super().third_move_to_pose(pose,constraint_pose=constraint_pose,
                                          use_point_cloud=use_point_cloud,use_attach=use_attach,save_freq=save_freq)

    def grasp_actor(self,actor,arm_tag,*args,**kwargs):
        result=super().grasp_actor(actor,arm_tag,*args,**kwargs)
        if result[1] and getattr(self,'_triarm_contact',None) is not None:
            result[1][-1].args['_controlled_contact']=self._triarm_contact.issue_grasp(actor,ArmTag(arm_tag).canonical)
        return result

    def place_actor(self,actor,arm_tag,target_pose,*args,**kwargs):
        result=super().place_actor(actor,arm_tag,target_pose,*args,**kwargs)
        if result[1] and getattr(self,'_triarm_contact',None) is not None:
            if result[1][-1].action!='gripper':raise ValueError('Controlled placement requires explicit release')
            place,release=self._triarm_contact.issue_place(actor,ArmTag(arm_tag).canonical,target_pose)
            result[1][0].args['_controlled_contact']=place
            result[1][1].args['_controlled_contact']=self._triarm_contact.issue_descent(actor,ArmTag(arm_tag).canonical,target_pose)
            result[1][-1].args['_controlled_contact']=release
        return result

    def load_actors(self):
        # Explicit identities retain compatibility with source-only codegen checks.
        self.block_0 = create_actor(scene=self, pose=sapien.Pose([-.24, .10, .743], self.UPRIGHT), modelname='triarm_woodenblock_annotated', model_id=3, convex=True)
        self.block_1 = create_actor(scene=self, pose=sapien.Pose([.24, .10, .743], self.UPRIGHT), modelname='triarm_woodenblock_annotated', model_id=3, convex=True)
        self.block_2 = create_actor(scene=self, pose=sapien.Pose([0., .02, .743], self.UPRIGHT), modelname='triarm_woodenblock_annotated', model_id=3, convex=True)
        for actor in (self.block_0, self.block_1, self.block_2):
            if actor is None:
                raise RuntimeError('Wooden block candidate asset is missing')
            actor.set_mass(.05)
            self.add_prohibit_area(actor, padding=.04)
        self._load_sort_zones()

    def _load_sort_zones(self):
        self.sort_zones = []
        for index, (xy, color) in enumerate(zip(self.GOALS, ((.8, .2, .2), (.2, .4, .8), (.2, .7, .3)))):
            pad = create_box(scene=self, pose=sapien.Pose([*xy, .741]),
                             half_size=[.12, .10, .001], color=color,
                             is_static=True, name='sort_zone_' + str(index))
            self.sort_zones.append(pad)
            self.add_prohibit_area(pad, padding=.02)

    def get_sort_target(self, arm_tag):
        """Return an actor-origin position with a world-aligned placement frame.

        Metres and [x,y,z,qw,qx,qy,qz]; quaternion is [1,0,0,0], not the
        wooden block's own quaternion. The block's local +Y is upright.
        Use functional_point_id=None, constrain='free', is_open=True, dis=0.0,
        pre_dis=0.08, pre_dis_axis=[0.0, 0.0, -1.0]. The runtime aligns local
        +Y to target +Z; this world-aligned target keeps an upright block upright.
        The negative target-Z float vector produces an 8 cm upward approach
        offset because the placement API subtracts it. Height includes table bias
        and the 2 mm pad. This helper does not certify reachability or collision safety.
        """
        index = {'arm_0': 0, 'arm_1': 1, 'arm_2': 2}[arm_tag.canonical]
        return [*self.GOALS[index], self.ORIGIN_Z + self.table_z_bias, 1.0, 0.0, 0.0, 0.0]

    def play_once(self):
        raise NotImplementedError('Use the separately generated, statically checked expert candidate')

    def _sort_grasp_candidates(self, origin, center, arm_tag):
        """Task-local Piper poses with 20mm standoff and centered loaded pads.

        The asset, public gripper bias and collision models are unchanged.
        Reachability screening is not a guarantee of physical grasp success.
        """
        if arm_tag.canonical != 'arm_2':
            return self.robot.create_target_pose_list(origin, center, arm_tag)
        center_pose = transforms._toPose(center)
        towards = np.asarray(self.robot.third_entity_origin_pose.p, dtype=float) - center_pose.p
        towards[2] = 0.
        length = np.linalg.norm(towards)
        if not np.isfinite(towards).all() or length < 1e-6:
            raise ValueError('Piper needs a defined horizontal approach direction')
        towards /= length
        lower, upper = self.robot.third_rotate_lim
        poses = []
        for index in range(CONFIGS.ROTATE_NUM):
            pose = transforms.rotate_along_axis(
                origin, center, [0, 1, 0], lower + (upper - lower) * index / CONFIGS.ROTATE_NUM,
                axis_type='target', towards=towards.tolist())
            # Native loaded pad centroids were 4.46mm baseward of the block
            # center of mass. Correct the horizontal lever without lowering
            # the grasp or changing the public gripper reference offset.
            pose[:3] = (np.asarray(pose[:3]) - .02 * t3d.quaternions.quat2mat(pose[3:])[:, 0]
                        - .0045 * towards).tolist()
            poses.append(pose)
        return poses

    def choose_grasp_pose(self, actor, arm_tag, pre_dis=.1, target_dis=0, contact_point_id=None):
        """Select a task grasp only after approach, grasp and 10cm lift planning.

        Each segment starts at the preceding segment's terminal joint state.
        Physical execution still replans from measured state and can fail.
        Explicit contact IDs are respected; the Piper example uses contact 1.
        """
        arm_tag = ArmTag(arm_tag)
        side = {'arm_0': 'left', 'arm_1': 'right', 'arm_2': 'third'}[arm_tag.canonical]
        if not (np.isfinite(pre_dis) and np.isfinite(target_dis) and pre_dis >= target_dis >= 0):
            raise ValueError('Invalid grasp approach distances')
        entity = getattr(self.robot, side + '_entity')
        names = [joint.get_name() for joint in entity.get_active_joints()]
        indices = [names.index(name) for name in getattr(self.robot, side + '_arm_joints_name')]
        initial = entity.get_qpos().copy()
        plan = getattr(self.robot, side + '_plan_path')
        ids = ([i for i, _ in actor.iter_contact_points()] if contact_point_id is None
               else contact_point_id if isinstance(contact_point_id, list) else [contact_point_id])
        for contact_id in ids:
            contact = actor.get_contact_point(contact_id, 'matrix')
            if contact is None:
                continue
            frame = contact @ np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
            origin = [*(frame[:3, 3] + frame[:3, :3] @ np.array([-.12 - pre_dis, 0, 0])),
                      *t3d.quaternions.mat2quat(frame[:3, :3])]
            poses = self._sort_grasp_candidates(origin, actor.get_contact_point(contact_id, 'list'), arm_tag)
            preferred = len(poses) - 1 if arm_tag.canonical == 'arm_2' else min(2, len(poses) - 1)
            order = [preferred] + [i for i in range(len(poses)) if i != preferred]
            for index in order:
                pre = np.asarray(poses[index], dtype=float)
                grasp = pre.copy()
                grasp[:3] += t3d.quaternions.quat2mat(pre[3:])[:, 0] * (pre_dis - target_dis)
                lift = grasp.copy()
                lift[2] += .10
                qpos = initial.copy()
                for goal, constraint in ((pre, None), (grasp, [1, 1, 1, 0, 0, 0]), (lift, None)):
                    result = plan(goal.tolist(), constraint_pose=constraint, last_qpos=qpos)
                    if result['status'] != 'Success':
                        break
                    path = np.asarray(result['position'])
                    if (qpos.dtype.kind != 'f' or path.ndim != 2 or len(path) == 0
                            or path.shape[1] != len(indices) or not np.isfinite(path).all()):
                        raise ValueError('Invalid task grasp planning trajectory')
                    qpos[indices] = path[-1]
                else:
                    if not hasattr(self, '_sort_grasp_selection'):
                        self._sort_grasp_selection = []
                    self._sort_grasp_selection.append(dict(arm=arm_tag.canonical, contact=contact_id, tilt=index))
                    return pre.tolist(), grasp.tolist()
        self.plan_success = False
        raise RuntimeError('No feasible approach/grasp/10cm lift candidate for ' + arm_tag.canonical)

    def _step_scene(self):
        super()._step_scene()
        if getattr(self, '_sort_ready', False):
            self._update_sort_success()

    def _actor_contacts_arm_gripper(self, actor, arm_tag):
        """Match actual entities in scene contacts, never repeated link names.

        Task-local query only: no state changes, force filtering or clearance
        exemptions. Either contact-body order counts as finger contact.
        """
        canonical = getattr(arm_tag, 'canonical', arm_tag)
        sides = {'arm_0': 'left', 'arm_1': 'right', 'arm_2': 'third'}
        if canonical not in sides:
            raise ValueError('Unsupported sorting-task arm: ' + str(canonical))
        fingers = [joint[0].child_link.entity
                   for joint in getattr(self.robot, sides[canonical] + '_gripper')]
        if not fingers:
            raise ValueError('Missing gripper finger entities: ' + canonical)
        for contact in self.scene.get_contacts():
            first, second = (body.entity for body in contact.bodies)
            if ((first is actor.actor and any(second is finger for finger in fingers))
                    or (second is actor.actor and any(first is finger for finger in fingers))):
                return True
        return False

    def _update_sort_success(self):
        if not self._sort_ready or self._sort_last_step == self._sim_step:
            return
        now = self._sim_time
        dt = None if self._sort_last_time is None else now - self._sort_last_time
        self._sort_last_time = now
        self._sort_last_step = self._sim_step
        local = np.array([[x, y, z] for x in (self.LOCAL_MIN[0], self.LOCAL_MAX[0])
                          for y in (self.LOCAL_MIN[1], self.LOCAL_MAX[1])
                          for z in (self.LOCAL_MIN[2], self.LOCAL_MAX[2])])
        corners = []
        valid = bool(np.isfinite(now) and dt is not None and dt > 0)
        for index, name in enumerate(self.BLOCKS):
            actor = getattr(self, name)
            matrix = actor.get_pose().to_transformation_matrix()
            world = local @ matrix[:3, :3].T + matrix[:3, 3]
            corners.append(world)
            in_zone = np.all(np.abs(world[:, :2] - self.GOALS[index]) <= self.ZONE_HALF - .005)
            on_pad = abs(np.min(world[:, 2]) - (self.SURFACE_Z + self.table_z_bias)) <= .003
            upright = matrix[2, 1] > .98
            released = all(getattr(self.robot, 'is_' + side + '_gripper_open')()
                           for side in ('left', 'right', 'third'))
            no_contact = not any(self._actor_contacts_arm_gripper(actor, 'arm_' + str(i)) for i in range(3))
            valid = bool(valid and np.isfinite(world).all() and in_zone and on_pad and upright and released and no_contact)
        corners = np.asarray(corners)
        if self._sort_previous is None or dt is None or dt <= 0:
            valid = False
        else:
            # Corner speed includes rotation as well as translation.
            valid = bool(valid and np.max(np.linalg.norm(corners - self._sort_previous, axis=2)) / dt <= .01)
        self._sort_previous = corners.copy()
        if not valid:
            self._sort_stable_since = None
            self._sort_success = False
        else:
            if self._sort_stable_since is None:
                self._sort_stable_since = now
            self._sort_success = bool(now - self._sort_stable_since >= self.SUCCESS_STABLE_SECONDS)

    def check_success(self):
        return bool(getattr(self, '_sort_ready', False) and self._sort_success
                    and not getattr(self,'safety_abort',False))
