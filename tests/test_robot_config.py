"""Configuration contracts; no simulator, policy model or GPU required."""
import copy
import importlib
import sys
import tempfile
import shutil
from test_tri_panda_config import panda_config, HOME
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class RobotConfigTest(unittest.TestCase):
    def setUp(self):
        self.loader = importlib.import_module("scripts.robot_config")
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config_dir = self.root / "env_cfg" / "task_config"
        self.config_dir.mkdir(parents=True)
        for name, dims, dual in (("aloha", [6, 6], True), ("piper", [6, 6], False), ("franka", [7, 7], False)):
            robot_dir = self.root / "assets" / name
            robot_dir.mkdir(parents=True)
            self.write_yaml(robot_dir / "config.yml", {
                "arm_joints_name": [[f"j{i}" for i in range(d)] for d in dims],
                "move_group": ["ee0", "ee1"], "ee_joints": ["joint0", "joint1"],
                "gripper_name": [{"base": "g0", "mimic": []}, {"base": "g1", "mimic": []}],
                "robot_pose": [[0, -0.6, 0, 1, 0, 0, 0]], "dual_arm": dual,
            })
        self.write_yaml(self.config_dir / "_embodiment_config.yml", {
            name: {"file_path": f"./assets/{name}"} for name in ("aloha", "piper", "franka")
        })
        self.write_yaml(self.config_dir / "_camera_config.yml", {"D435": {"h": 240, "w": 320}})
        panda = self.root / "assets/embodiments/franka-panda"
        panda.mkdir(parents=True)
        for name in ("config.yml", "panda.urdf", "panda.srdf", "curobo_tmp.yml", "collision_franka.yml"):
            shutil.copyfile(ROOT / "assets/embodiments/franka-panda" / name, panda / name)
        shutil.copytree(ROOT / 'assets/embodiments/franka-panda/franka_description',panda/'franka_description')
        registry = yaml.safe_load((self.config_dir / "_embodiment_config.yml").read_text())
        registry['franka-panda'] = {'file_path': './assets/embodiments/franka-panda'}
        self.write_yaml(self.config_dir / "_embodiment_config.yml", registry)
        profile = self.root / "env_cfg/robot_profiles/tri_panda.yml"
        profile.parent.mkdir()
        shutil.copyfile(ROOT / "env_cfg/robot_profiles/tri_panda.yml", profile)
        self.tri = panda_config()
        self.tri['camera'] = {"head_camera_type": "D435", "wrist_camera_type": "D435"}

    def write_yaml(self, path, value):
        path.write_text(yaml.safe_dump(value), encoding="utf-8")

    def resolve(self, config):
        return self.loader.resolve_robot_config(config, config_root=self.config_dir)

    def test_triarm_resolves_three_physical_slots_and_24_joint_action_values(self):
        args, name = self.resolve(self.tri)
        self.assertEqual(name, "franka_panda_triarm")
        self.assertEqual(args["arm_order"], ["arm_0", "arm_1", "arm_2"])
        self.assertEqual(args["arm_joint_dims"], [7, 7, 7])
        self.assertEqual(args["joint_action_dim"], 24)
        self.assertEqual(args["third_arm_slot"], 0)
        self.assertEqual(args["third_arm_id"], "arm_2")
        self.assertFalse(args["dual_arm_embodied"])
        self.assertTrue(args["multi_robot"])
        self.assertEqual(args["left_embodiment_config"]["robot_pose"][0], self.tri["robots"][0]["base_pose"])
        self.assertEqual(args["third_embodiment_config"]["robot_pose"][0], self.tri["robots"][2]["base_pose"])

    def test_legacy_shared_dual_arm_defaults_and_dimensions(self):
        args, name = self.resolve({"embodiment": ["aloha"]})
        self.assertEqual(name, "aloha")
        self.assertEqual(args["robot_mode"], "dual_arm")
        self.assertEqual(args["arm_order"], ["left", "right"])
        self.assertEqual(args["arm_joint_dims"], [6, 6])
        self.assertEqual(args["joint_action_dim"], 14)
        self.assertTrue(args["dual_arm_embodied"])
        self.assertFalse(args["multi_robot"])
        self.assertNotIn("third_robot_file", args)

    def test_legacy_separate_mixed_robots_preserve_spacing_and_right_slot(self):
        args, name = self.resolve({"embodiment": ["piper", "franka", 0.6]})
        self.assertEqual(name, "piper+franka")
        self.assertFalse(args["dual_arm_embodied"])
        self.assertEqual(args["embodiment_dis"], 0.6)
        self.assertEqual(args["arm_joint_dims"], [6, 7])
        self.assertEqual(args["joint_action_dim"], 15)

    def test_resolution_does_not_mutate_caller_or_reuse_nested_configs(self):
        original = copy.deepcopy(self.tri)
        args, _ = self.resolve(self.tri)
        args["third_embodiment_config"]["robot_pose"][0][0] = 99
        args["left_embodiment_config"]["robot_pose"][0][0] = 88
        self.assertEqual(self.tri, original)
        self.assertEqual(args["right_embodiment_config"]["robot_pose"][0][0], .65)
        fresh, _ = self.resolve(self.tri)
        self.assertEqual(fresh["third_embodiment_config"]["robot_pose"][0][0], 0)

    def test_relative_asset_paths_resolve_from_repository_not_current_directory(self):
        args, _ = self.resolve(self.tri)
        self.assertEqual(Path(args["third_robot_file"]), self.root / "assets/embodiments/franka-panda")

    def test_task_loader_preserves_task_options_and_loads_camera_dimensions(self):
        config = dict(self.tri, save_path="custom/data", episode_num=12)
        self.write_yaml(self.config_dir / "test.yml", config)
        args, _ = self.loader.load_task_config("sample_task", "test", config_root=self.config_dir)
        self.assertEqual(args["task_name"], "sample_task")
        self.assertEqual(args["task_config"], "test")
        self.assertEqual(args["save_path"], "custom/data")
        self.assertEqual(args["episode_num"], 12)
        self.assertEqual((args["head_camera_h"], args["head_camera_w"]), (240, 320))

    def test_rejects_unsupported_arm_order_before_robot_creation(self):
        for order in (["arm_2", "arm_0", "arm_1"], ["arm_0", "arm_0", "arm_2"], ["left", "right", "third"]):
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, "arm_order"):
                self.resolve(dict(self.tri, arm_order=order))

    def test_rejects_incorrect_main_slot_or_third_id(self):
        for index, arm_index, key, value in ((0, 0, "slot", 1), (1, 0, "slot", 1), (2, 0, "id", "arm_1")):
            config = copy.deepcopy(self.tri)
            config["robots"][index]["arms"][arm_index][key] = value
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "slot|arm_2|arm_0|arm_1"):
                self.resolve(config)

    def test_rejects_invalid_third_slots(self):
        for slot in (-1, 2, 0.5, True):
            config = copy.deepcopy(self.tri)
            config["robots"][1]["arms"][0]["slot"] = slot
            with self.subTest(slot=slot), self.assertRaisesRegex(ValueError, "slot"):
                self.resolve(config)

    def test_rejects_invalid_base_poses(self):
        for pose in ([0, 1], [0, 0, 0, 0, 0, 0, 0], [float("nan"), 0, 0, 1, 0, 0, 0]):
            config = copy.deepcopy(self.tri)
            config["robots"][1]["base_pose"] = pose
            with self.subTest(pose=pose), self.assertRaisesRegex(ValueError, "base_pose"):
                self.resolve(config)

    def test_rejects_wrong_robot_count_or_arm_count(self):
        config = copy.deepcopy(self.tri)
        config["robots"] = config["robots"][:1]
        with self.assertRaisesRegex(ValueError, "three|3|Each Panda"):
            self.resolve(config)
        config = copy.deepcopy(self.tri)
        config["robots"][0]["arms"].pop()
        with self.assertRaisesRegex(ValueError, "three|3|Each Panda"):
            self.resolve(config)

    def test_rejects_single_robot_used_as_shared_main_body(self):
        config = copy.deepcopy(self.tri)
        config["robots"][0]["embodiment"] = "piper"
        with self.assertRaisesRegex(ValueError, "franka-panda"):
            self.resolve(config)

    def test_unknown_mode_or_embodiment_produces_explicit_error(self):
        with self.assertRaisesRegex(ValueError, "robot_mode"):
            self.resolve({"robot_mode": "four_arm"})
        with self.assertRaisesRegex(ValueError, "Unknown embodiment"):
            self.resolve({"embodiment": ["missing"]})

    def test_rejects_dual_arm_body_as_third_robot(self):
        config = copy.deepcopy(self.tri)
        config["robots"][1]["embodiment"] = "aloha"
        with self.assertRaisesRegex(ValueError, "franka-panda"):
            self.resolve(config)

    def test_rejects_unknown_enabled_wrist_camera_before_scene_creation(self):
        config = copy.deepcopy(self.tri)
        config["camera"].update(collect_wrist_camera=True, wrist_camera_type="missing")
        self.write_yaml(self.config_dir / "bad_camera.yml", config)
        with self.assertRaisesRegex(ValueError, "wrist_camera_type"):
            self.loader.load_task_config("sample_task", "bad_camera", config_root=self.config_dir)

    def test_bad_dual_arm_config_fails_before_scene_creation(self):
        for embodiment in (None, "aloha", [], ["aloha", "piper"]):
            with self.subTest(embodiment=embodiment), self.assertRaisesRegex(ValueError, "embodiment"):
                self.resolve({"embodiment": embodiment})


if __name__ == "__main__":
    unittest.main()
