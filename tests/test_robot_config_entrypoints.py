"""Exercise real entry-point configuration loaders without creating a simulator."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class ConfigurationEntrypointsTest(unittest.TestCase):
    def test_eval_accepts_existing_triarm_configuration(self):
        from scripts.eval_policy_xpolicylab import load_task_args
        args, name = load_task_args({
            "task_name": "place_three_objects_tray_triarm", "task_config": "triarm_clean",
            "policy_name": "configuration_test", "ckpt_name": "test_checkpoint",
        })
        self.assertEqual(name, "franka_panda_triarm")
        self.assertEqual(args["third_arm_id"], "arm_2")
        self.assertEqual(args["ckpt_setting"], "test_checkpoint")
        self.assertTrue(args["data_type"]["rgb"])

    def test_collection_and_evaluation_resolve_identical_robot_and_camera_layouts(self):
        from scripts import collect_data, eval_policy_xpolicylab
        self.assertTrue(callable(getattr(collect_data, "load_task_args", None)),
                        "collection needs a reusable configuration entry point")
        for config in ("demo_clean", "demo_randomized", "triarm_clean", "triarm_randomized", "triarm_wallless_smoke"):
            with self.subTest(config=config):
                collected, collection_name = collect_data.load_task_args("configuration_test", config)
                evaluated, evaluation_name = eval_policy_xpolicylab.load_task_args({
                    "task_name": "configuration_test", "task_config": config, "policy_name": "test",
                })
                self.assertEqual(collection_name, evaluation_name)
                for key in ("robot_mode", "arm_order", "arm_joint_dims", "joint_action_dim",
                            "left_robot_file", "right_robot_file", "left_embodiment_config",
                            "right_embodiment_config", "third_robot_file", "third_embodiment_config",
                            "third_arm_slot", "third_arm_id", "head_camera_h", "head_camera_w"):
                    self.assertEqual(collected.get(key), evaluated.get(key), f"{config}: {key}")


if __name__ == "__main__":
    unittest.main()
