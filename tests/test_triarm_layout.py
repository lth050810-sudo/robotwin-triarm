import importlib.util
import math
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TRIARM_CONFIG = ROOT / "env_cfg" / "task_config" / "triarm_clean.yml"
LAYOUT_MODULE = ROOT / "envs" / "triarm_layout.py"


def load_should_create_wall():
    if not LAYOUT_MODULE.exists():
        return lambda robot_mode: True

    spec = importlib.util.spec_from_file_location("triarm_layout", LAYOUT_MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.should_create_wall


class TriArmLayoutTest(unittest.TestCase):
    def test_triarm_removes_wall_without_changing_dual_arm_behavior(self):
        should_create_wall = load_should_create_wall()

        self.assertIs(should_create_wall("dual_arm"), True)
        self.assertIs(should_create_wall("tri_arm"), False)

    def test_third_arm_is_on_the_far_side_and_faces_table_center(self):
        config = yaml.safe_load(TRIARM_CONFIG.read_text(encoding="utf-8"))
        third_pose = config["robots"][2]["base_pose"]

        self.assertEqual(third_pose[:3], [0.0, 0.65, 0.75])
        self.assertTrue(
            math.isclose(third_pose[3], math.sqrt(0.5), abs_tol=1e-3)
        )
        self.assertEqual(third_pose[4:6], [0.0, 0.0])
        self.assertTrue(
            math.isclose(third_pose[6], -math.sqrt(0.5), abs_tol=1e-3)
        )


if __name__ == "__main__":
    unittest.main()
