import ast
import unittest
from pathlib import Path

import numpy as np
import sapien

from envs.utils.transforms import get_place_pose


ROOT = Path(__file__).resolve().parents[1]
TASK_PATH = ROOT / "envs" / "place_knife_fork_plate.py"


class PlaceKnifeForkPlatePoseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse(TASK_PATH.read_text(encoding="utf-8"))

    @classmethod
    def assigned_literal(cls, name):
        for node in ast.walk(cls.tree):
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
                return ast.literal_eval(node.value)
        raise AssertionError(f"missing assignment for {name}")

    @classmethod
    def place_keyword(cls, name):
        for node in ast.walk(cls.tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "place_actor":
                keywords = {keyword.arg: keyword.value for keyword in node.keywords}
                if name in keywords:
                    return ast.literal_eval(keywords[name])
        raise AssertionError(f"missing place_actor keyword {name}")

    def test_task_place_orientation_produces_finite_flat_pose(self):
        utensil_qpos = self.assigned_literal("utensil_qpos")
        target_qpos = self.assigned_literal("target_qpos")
        constrain = self.place_keyword("constrain")

        actor_pose = sapien.Pose([0.0, 0.0, 0.0], utensil_qpos)
        target_pose = sapien.Pose([0.0, 0.0, 0.0], target_qpos)
        result = get_place_pose(
            actor_pose,
            target_pose,
            constrain=constrain,
            z_transform=True,
        )

        self.assertTrue(np.isfinite(result).all(), result)
        final_pose = sapien.Pose(result[:3], result[3:])
        rotation = final_pose.to_transformation_matrix()[:3, :3]
        thin_axis = rotation @ np.array([1.0, 0.0, 0.0])
        long_axis = rotation @ np.array([0.0, 1.0, 0.0])
        self.assertGreater(abs(np.dot(thin_axis, [0.0, 0.0, 1.0])), 0.999)
        self.assertGreater(abs(np.dot(long_axis, [0.0, 1.0, 0.0])), 0.999)


if __name__ == "__main__":
    unittest.main()
