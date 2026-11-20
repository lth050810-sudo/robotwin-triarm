import importlib.util
import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INSTRUCTION_PATH = (
    ROOT / "description" / "task_instruction" / "place_three_objects_tray_triarm.json"
)
GENERATOR_PATH = ROOT / "description" / "utils" / "generate_episode_instructions.py"
DESCRIPTION_PATHS = {
    "bottle": ROOT / "description" / "objects_description" / "001_bottle" / "base13.json",
    "cup": ROOT / "description" / "objects_description" / "021_cup" / "base0.json",
    "block": ROOT / "description" / "objects_description" / "086_woodenblock" / "base3.json",
    "tray": ROOT / "description" / "objects_description" / "008_tray" / "base3.json",
}
PLACEHOLDER_RE = re.compile(r"\{([A-Za-z])\}")
OBJECTS = {"A", "B", "C", "D"}
ARMS = {"a", "b", "c"}


def load_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_generator():
    spec = importlib.util.spec_from_file_location("triarm_episode_generator", GENERATOR_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TriarmLanguageContractTest(unittest.TestCase):
    def test_instruction_counts_uniqueness_placeholders_and_spatial_roles(self):
        data = load_json(INSTRUCTION_PATH)
        self.assertEqual(50, len(data["seen"]))
        self.assertEqual(10, len(data["unseen"]))
        corpus = data["seen"] + data["unseen"]
        self.assertEqual(60, len(set(corpus)))

        expected_arm_counts = {"seen": 25, "unseen": 5}
        for split in ("seen", "unseen"):
            arm_aware = 0
            for instruction in data[split]:
                placeholders = set(PLACEHOLDER_RE.findall(instruction))
                self.assertTrue(OBJECTS.issubset(placeholders), instruction)
                present_arms = placeholders & ARMS
                self.assertIn(present_arms, (set(), ARMS), instruction)
                lower = instruction.lower()
                self.assertRegex(lower, r"\bleft\b", instruction)
                self.assertRegex(lower, r"\bright\b", instruction)
                self.assertRegex(lower, r"\b(middle|center)\b", instruction)
                self.assertNotIn("?", instruction)
                if present_arms:
                    arm_aware += 1
                else:
                    self.assertIsNone(
                        re.search(r"\b(arm|arms|robot|robots|gripper|grippers)\b", lower),
                        instruction,
                    )
            self.assertEqual(expected_arm_counts[split], arm_aware)

    def test_episode_generator_accepts_both_placeholder_forms_and_replaces_all(self):
        data = load_json(INSTRUCTION_PATH)
        generator = load_generator()
        episode = {
            "{A}": "001_bottle/base13",
            "{B}": "021_cup/base0",
            "{C}": "086_woodenblock/base3",
            "{D}": "008_tray/base3",
            "{a}": "left Aloha",
            "{b}": "right Aloha",
            "{c}": "opposite Piper",
        }
        seen = generator.filter_instructions(list(data["seen"]), episode)
        unseen = generator.filter_instructions(list(data["unseen"]), episode)
        self.assertEqual(50, len(seen))
        self.assertEqual(10, len(unseen))
        generated = [generator.replace_placeholders(item, episode) for item in seen]
        generated += [generator.replace_placeholders_unseen(item, episode) for item in unseen]
        for instruction in generated:
            self.assertNotRegex(instruction, r"\{[A-Za-z]\}")
            self.assertNotIn("arm arm", instruction.lower())

    def test_selected_asset_descriptions_are_short_unique_and_noun_centered(self):
        for noun, path in DESCRIPTION_PATHS.items():
            data = load_json(path)
            descriptions = data["seen"] + data["unseen"]
            self.assertEqual(12, len(data["seen"]), path)
            self.assertEqual(3, len(data["unseen"]), path)
            self.assertEqual(15, len(set(descriptions)), path)
            for description in descriptions:
                words = description.split()
                self.assertLessEqual(len(words), 6, description)
                self.assertIn(noun, [word.lower() for word in words], description)
                self.assertNotIn(words[0].lower(), {"a", "an", "the"}, description)
                self.assertNotRegex(description, r"[,?]", description)


if __name__ == "__main__":
    unittest.main()
