import importlib
import sys
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG_PATH = ROOT / "env_cfg" / "task_config" / "triarm_clean.yml"
LIMIT_PATH = ROOT / "env_cfg" / "task_config" / "_eval_step_limit.yml"


class TriarmTaskRegistrationTest(unittest.TestCase):
    def test_triarm_config_preserves_required_arm_order_and_embodiment(self):
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertEqual("tri_arm", config["robot_mode"])
        self.assertEqual(["arm_0", "arm_1", "arm_2"], config["arm_order"])
        self.assertEqual("franka_panda_triarm", config["embodiment_name"])
        self.assertEqual(0, config["render_freq"])

    def test_dynamic_task_loader_can_import_matching_class(self):
        module = importlib.import_module("envs.place_three_objects_tray_triarm")
        task_class = getattr(module, "place_three_objects_tray_triarm")
        self.assertEqual("place_three_objects_tray_triarm", task_class.__name__)

    def test_evaluation_step_limit_starts_at_one_thousand(self):
        limits = yaml.safe_load(LIMIT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(1000, limits.get("place_three_objects_tray_triarm"))


if __name__ == "__main__":
    unittest.main()
