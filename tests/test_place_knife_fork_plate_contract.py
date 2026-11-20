import ast
import importlib.util
import json
import py_compile
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TASK_PATH = ROOT / "envs" / "place_knife_fork_plate.py"
INSTRUCTION_PATH = ROOT / "description" / "task_instruction" / "place_knife_fork_plate.json"
GENERATOR_PATH = ROOT / "description" / "utils" / "generate_episode_instructions.py"
EVAL_LIMIT_PATH = ROOT / "env_cfg" / "task_config" / "_eval_step_limit.yml"
DESCRIPTION_PATHS = {
    "plate": ROOT / "description" / "objects_description" / "003_plate" / "base0.json",
    "fork": ROOT / "description" / "objects_description" / "033_fork" / "base0.json",
    "knife": ROOT / "description" / "objects_description" / "034_knife" / "base0.json",
}
PLACEHOLDER_RE = re.compile(r"\{([A-Za-z])\}")
OBJECT_PLACEHOLDERS = {"A", "B", "C"}
ALL_PLACEHOLDERS = {"A", "B", "C", "a", "b"}


class PlaceKnifeForkPlateContractTest(unittest.TestCase):
    @staticmethod
    def load_json(path):
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def load_generator():
        spec = importlib.util.spec_from_file_location("episode_instruction_generator", GENERATOR_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_task_module_compiles_and_exposes_required_contract(self):
        self.assertTrue(TASK_PATH.is_file(), f"missing task module: {TASK_PATH}")
        py_compile.compile(str(TASK_PATH), doraise=True)

        tree = ast.parse(TASK_PATH.read_text(encoding="utf-8"))
        task_class = next(
            (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "place_knife_fork_plate"),
            None,
        )
        self.assertIsNotNone(task_class, "task class name must match the module name")
        methods = {node.name for node in task_class.body if isinstance(node, ast.FunctionDef)}
        self.assertTrue({"setup_demo", "load_actors", "play_once", "check_success"}.issubset(methods))

        strings = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        self.assertTrue({"003_plate", "033_fork", "034_knife"}.issubset(strings))
        self.assertTrue({"{A}", "{B}", "{C}", "{a}", "{b}"}.issubset(strings))

        calls = [node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
        self.assertGreaterEqual(calls.count("grasp_actor"), 2)
        self.assertGreaterEqual(calls.count("place_actor"), 2)

        place_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "place_actor"
        ]
        self.assertEqual(2, len(place_calls))
        for call in place_calls:
            keywords = {keyword.arg: keyword.value for keyword in call.keywords}
            self.assertIn("constrain", keywords)
            self.assertIsInstance(keywords["constrain"], ast.Constant)
            self.assertEqual("free", keywords["constrain"].value)
            self.assertNotIn("actor_axis", keywords)
            self.assertNotIn("align_axis", keywords)
            self.assertIn("pre_dis_axis", keywords, "utensils must approach the plate from above")
            axis = keywords["pre_dis_axis"]
            self.assertIsInstance(axis, ast.List)
            self.assertEqual([0, 1, 0], [item.value for item in axis.elts])

        functional_point_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get_functional_point"
        ]
        self.assertGreaterEqual(len(functional_point_calls), 2)
        for call in functional_point_calls:
            self.assertGreaterEqual(len(call.args), 2, "functional points used through .p must request pose output")
            self.assertIsInstance(call.args[1], ast.Constant)
            self.assertEqual("pose", call.args[1].value)

        target_point_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get_target_point"
        ]
        self.assertGreaterEqual(len(target_point_calls), 4, "placement and success must use asset center points")
        for call in target_point_calls:
            self.assertEqual(2, len(call.args))
            self.assertEqual(0, call.args[0].value)
            self.assertEqual("pose", call.args[1].value)

    def test_instruction_split_placeholders_and_arm_ratio(self):
        self.assertTrue(INSTRUCTION_PATH.is_file(), f"missing instruction file: {INSTRUCTION_PATH}")
        data = self.load_json(INSTRUCTION_PATH)
        self.assertEqual(50, len(data["seen"]))
        self.assertEqual(10, len(data["unseen"]))
        self.assertEqual(60, len(set(data["seen"] + data["unseen"])), "instructions must be unique")

        expected_arm_counts = {"seen": 25, "unseen": 5}
        for split in ("seen", "unseen"):
            arm_aware = 0
            for instruction in data[split]:
                placeholders = set(PLACEHOLDER_RE.findall(instruction))
                self.assertTrue(OBJECT_PLACEHOLDERS.issubset(placeholders), instruction)
                self.assertIn(placeholders, (OBJECT_PLACEHOLDERS, ALL_PLACEHOLDERS), instruction)
                if placeholders == ALL_PLACEHOLDERS:
                    arm_aware += 1
                else:
                    self.assertIsNone(re.search(r"\barms?\b", instruction, re.IGNORECASE), instruction)
            self.assertEqual(expected_arm_counts[split], arm_aware)

        corpus = " ".join(data["seen"] + data["unseen"]).lower()
        for verb in ("grab", "slide", "move", "set", "place"):
            self.assertRegex(corpus, rf"\b{verb}\w*\b")

    def test_episode_generator_accepts_and_replaces_every_instruction(self):
        data = self.load_json(INSTRUCTION_PATH)
        generator = self.load_generator()
        episode = {
            "{A}": "034_knife/base0",
            "{B}": "033_fork/base0",
            "{C}": "003_plate/base0",
            "{a}": "right",
            "{b}": "left",
        }

        filtered_seen = generator.filter_instructions(list(data["seen"]), episode)
        filtered_unseen = generator.filter_instructions(list(data["unseen"]), episode)
        self.assertEqual(50, len(filtered_seen))
        self.assertEqual(10, len(filtered_unseen))

        generated = [generator.replace_placeholders(item, episode) for item in filtered_seen]
        generated += [generator.replace_placeholders_unseen(item, episode) for item in filtered_unseen]
        self.assertEqual(60, len(generated))
        for instruction in generated:
            self.assertNotRegex(instruction, r"\{[A-Za-z]\}")
            self.assertNotIn("arm arm", instruction.lower())

    def test_object_descriptions_follow_prompt_contract(self):
        forbidden_articles = {"a", "an", "the"}
        for object_name, path in DESCRIPTION_PATHS.items():
            data = self.load_json(path)
            self.assertEqual(object_name, data["raw_description"])
            self.assertEqual(12, len(data["seen"]), path)
            self.assertEqual(3, len(data["unseen"]), path)
            self.assertEqual(15, len(set(data["seen"] + data["unseen"])), path)
            for description in data["seen"] + data["unseen"]:
                words = description.split()
                self.assertLessEqual(len(words), 6, description)
                self.assertIn(object_name, description.lower(), description)
                self.assertTrue(forbidden_articles.isdisjoint(word.lower() for word in words), description)
                self.assertNotRegex(description, r"[,?]", description)

    def test_evaluation_step_limit_is_registered(self):
        limits = {}
        for line in EVAL_LIMIT_PATH.read_text(encoding="utf-8").splitlines():
            if ":" in line:
                name, value = line.split(":", 1)
                limits[name.strip()] = int(value.strip())
        self.assertEqual(600, limits.get("place_knife_fork_plate"))


if __name__ == "__main__":
    unittest.main()
