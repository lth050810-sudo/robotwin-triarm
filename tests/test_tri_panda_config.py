"""Three independent Panda bindings; legacy dual-arm behavior stays separate."""
import copy
from pathlib import Path
import unittest

from scripts.robot_config import resolve_robot_config

ROOT = Path(__file__).resolve().parents[1]
HOME = [0., .19634954084936207, 0., -2.617993877991494, 0., 2.941592653589793, .7853981633974483]


def panda_config():
    poses = [[-.65, 0., .75, 1., 0., 0., 0.],
             [.65, 0., .75, 0., 0., 0., 1.],
             [0., .65, .75, .7071067811865476, 0., 0., -.7071067811865476]]
    return dict(robot_mode='tri_arm', arm_order=['arm_0', 'arm_1', 'arm_2'],
                embodiment_name='franka_panda_triarm',
                robot_profile='env_cfg/robot_profiles/tri_panda.yml',
                robots=[dict(id=f'panda_{i}', embodiment='franka-panda', base_pose=p,
                             initial_arm_qpos=HOME.copy(), arms=[dict(id=f'arm_{i}', slot=0)])
                        for i, p in enumerate(poses)])


class PandaConfigTests(unittest.TestCase):
    def resolve(self, config):
        return resolve_robot_config(config)

    def test_three_physical_entities_and_exact_joint_layout(self):
        args, name = self.resolve(panda_config())
        self.assertEqual(name, 'franka_panda_triarm')
        self.assertFalse(args['dual_arm_embodied'])
        self.assertEqual(args['arm_joint_dims'], [7, 7, 7])
        self.assertEqual(args['joint_action_dim'], 24)
        self.assertEqual(args['embodiment_dis'], 0.)
        self.assertEqual(args['third_arm_slot'], 0)
        for i, side in enumerate(('left', 'right', 'third')):
            cfg = args[side+'_embodiment_config']
            slot = 1 if side == 'right' else 0
            self.assertEqual(cfg['arm_joints_name'][slot], [f'panda_joint{j}' for j in range(1, 8)])
            self.assertEqual(cfg['homestate'][slot], HOME)
            self.assertEqual(cfg['robot_pose'][0], panda_config()['robots'][i]['base_pose'])
            self.assertEqual(cfg['gripper_scale'], [0., .04])

    def test_configs_and_input_do_not_alias(self):
        source = panda_config(); before = copy.deepcopy(source)
        args, _ = self.resolve(source)
        args['left_embodiment_config']['homestate'][0][0] = 99
        args['right_embodiment_config']['robot_pose'][0][0] = 99
        self.assertEqual(source, before)
        self.assertEqual(args['third_embodiment_config']['homestate'][0], HOME)
        fresh, _ = self.resolve(source)
        self.assertEqual(fresh['left_embodiment_config']['homestate'][0], HOME)

    def test_old_two_plus_one_rejected_before_loading(self):
        cfg = panda_config(); cfg['robots'] = cfg['robots'][:2]
        with self.assertRaisesRegex(ValueError, 'three|3'):
            self.resolve(cfg)

    def test_duplicate_body_identity_rejected(self):
        cfg = panda_config(); cfg['robots'][2]['id'] = cfg['robots'][0]['id']
        with self.assertRaisesRegex(ValueError, 'unique|duplicate'):
            self.resolve(cfg)

    def test_wrong_model_arm_id_and_slot_rejected(self):
        for kind in ('model', 'arm', 'slot'):
            cfg = panda_config()
            if kind == 'model': cfg['robots'][1]['embodiment'] = 'piper'
            elif kind == 'arm': cfg['robots'][1]['arms'][0]['id'] = 'arm_0'
            else: cfg['robots'][1]['arms'][0]['slot'] = 1
            with self.subTest(kind=kind), self.assertRaises(ValueError): self.resolve(cfg)

    def test_each_initial_pose_validated_not_ignored(self):
        for i in range(3):
            for bad in ([0.]*6, [False]*7, [float('nan')]*7, [10.]*7):
                cfg = panda_config(); cfg['robots'][i]['initial_arm_qpos'] = bad
                with self.subTest(arm=i, bad=bad), self.assertRaises(ValueError): self.resolve(cfg)

    def test_planner_paths_resolve_from_template_without_writing_assets(self):
        import hashlib
        path = ROOT/'assets/embodiments/franka-panda/curobo.yml'
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        args, _ = self.resolve(panda_config())
        model = args['left_embodiment_config']['curobo_config']['robot_cfg']['kinematics']
        self.assertEqual(Path(model['urdf_path']), ROOT/'assets/embodiments/franka-panda/panda.urdf')
        self.assertTrue(Path(model['collision_spheres']).is_file())
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)

    def test_dual_panda_legacy_dimensions_unchanged(self):
        args, _ = self.resolve(dict(embodiment=['franka-panda', 'franka-panda', .8]))
        self.assertEqual(args['arm_joint_dims'], [7, 7])
        self.assertEqual(args['joint_action_dim'], 16)
        self.assertEqual(args['embodiment_dis'], .8)
        self.assertNotIn('third_robot_file', args)


if __name__ == '__main__': unittest.main()
