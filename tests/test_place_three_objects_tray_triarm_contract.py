import ast
import py_compile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TASK_PATH = ROOT / "envs" / "place_three_objects_tray_triarm.py"


class PlaceThreeObjectsTrayTriarmContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not TASK_PATH.exists():
            raise AssertionError(f"missing task module: {TASK_PATH}")
        py_compile.compile(str(TASK_PATH), doraise=True)
        cls.tree = ast.parse(TASK_PATH.read_text(encoding="utf-8"))

    def test_task_class_exposes_required_lifecycle(self):
        task_class = next(
            (
                node
                for node in self.tree.body
                if isinstance(node, ast.ClassDef)
                and node.name == "place_three_objects_tray_triarm"
            ),
            None,
        )
        self.assertIsNotNone(task_class)
        methods = {node.name for node in task_class.body if isinstance(node, ast.FunctionDef)}
        self.assertTrue(
            {"setup_demo", "load_actors", "play_once", "check_success"}.issubset(methods)
        )

    def test_task_uses_verified_assets_and_all_episode_placeholders(self):
        strings = {
            node.value
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        self.assertTrue(
            {"001_bottle", "021_cup", "086_woodenblock", "008_tray"}.issubset(strings)
        )
        self.assertTrue(
            {"{A}", "{B}", "{C}", "{D}", "{a}", "{b}", "{c}"}.issubset(strings)
        )
        self.assertTrue(
            {
                "001_bottle/base13",
                "021_cup/base0",
                "086_woodenblock/base3",
                "008_tray/base3",
            }.issubset(strings)
        )

    def test_all_three_arms_physically_grasp_place_release_and_retreat(self):
        strings = {
            node.value
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        self.assertTrue({"arm_0", "arm_1", "arm_2"}.issubset(strings))
        calls = [
            node.func.attr
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        ]
        self.assertGreaterEqual(calls.count("grasp_actor"), 2)
        self.assertGreaterEqual(calls.count("place_actor"), 1)
        self.assertEqual(3, calls.count("_place_and_retreat"))
        self.assertGreaterEqual(calls.count("back_to_origin"), 3)
        self.assertIn("_grasp_block_with_arm_2", calls)

    def test_success_requires_every_role_stage_and_nonzero_motion(self):
        names = {
            node.id for node in ast.walk(self.tree) if isinstance(node, ast.Name)
        } | {
            node.attr for node in ast.walk(self.tree) if isinstance(node, ast.Attribute)
        }
        required_stages = {
            "bottle_grasped_by_arm_0",
            "bottle_placed_left",
            "cup_grasped_by_arm_1",
            "cup_placed_right",
            "block_grasped_by_arm_2",
            "block_placed_center",
        }
        self.assertTrue(required_stages.issubset(names))
        self.assertIn("arm_motion_valid", names)
        self.assertIn("stable_observation_count", names)

    def test_task_never_teleports_an_object(self):
        forbidden = {"set_pose", "set_root_pose", "set_qpos"}
        calls = {
            node.func.attr
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        self.assertTrue(forbidden.isdisjoint(calls), calls & forbidden)

    def test_place_approach_axis_uses_float_components(self):
        axes = []
        for call in ast.walk(self.tree):
            if not isinstance(call, ast.Call):
                continue
            for keyword in call.keywords:
                if keyword.arg == "pre_dis_axis" and isinstance(keyword.value, ast.List):
                    axes.append(
                        [
                            element.value
                            for element in keyword.value.elts
                            if isinstance(element, ast.Constant)
                        ]
                    )
        self.assertEqual([[0.0, 1.0, 0.0]], axes)
        self.assertTrue(all(type(value) is float for value in axes[0]))


if __name__ == "__main__":
    unittest.main()
