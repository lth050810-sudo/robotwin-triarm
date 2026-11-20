import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest

from code_gen import triarm_generation as api
from code_gen.task_info import TRIARM_TASKS
from test_codegen_triarm import VALID


class OriginalPromptTests(unittest.TestCase):
    def test_prompt_contains_enriched_asset_semantics_and_original_code(self):
        task = copy.deepcopy(TRIARM_TASKS['place_three_objects_tray_triarm'])
        task['current_code'] = 'class gpt_place_three_objects_tray_triarm(place_three_objects_tray_triarm):\n    def play_once(self):\n        pass\n'
        before = copy.deepcopy(task)
        prompt = api.build_prompt(task)
        context = json.loads(prompt.split('Task and robot context:\n', 1)[1])
        cup = context['task']['actor_list']['self.cup']
        self.assertIn('functional_points', cup)
        self.assertEqual(cup['contact_points'][0]['id'], [0, 1, 2, 3])
        self.assertEqual(context['current_code'], task['current_code'])
        self.assertEqual(task, before)

    def test_examples_use_task_actors_three_literal_tags_and_valid_public_api(self):
        task = copy.deepcopy(TRIARM_TASKS['place_three_objects_tray_triarm'])
        context = json.loads(api.build_prompt(task).split('Task and robot context:\n', 1)[1])
        self.assertIn('function_examples', context)
        examples = context['function_examples']
        self.assertEqual(set(examples), {'sequential', 'simultaneous', 'grasp_lift_place', 'gripper_control', 'return_to_origin'})
        for source in examples.values():
            tree = ast.parse(source)
            compile(source, '<example-only>', 'exec')
            tags = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'ArmTag']
            self.assertEqual(set(tags), {'arm_0', 'arm_1', 'arm_2'})
            self.assertIn('gpt_place_three_objects_tray_triarm', api.validate_response(source, task))

    def test_model_examples_cover_original_action_workflow(self):
        task = copy.deepcopy(TRIARM_TASKS['place_three_objects_tray_triarm'])
        context = json.loads(api.build_prompt(task).split('Task and robot context:\n', 1)[1])
        calls = {node.func.attr for source in context['function_examples'].values()
                 for node in ast.walk(ast.parse(source))
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
        self.assertTrue({'grasp_actor', 'move_by_displacement', 'place_actor',
                         'open_gripper', 'close_gripper', 'back_to_origin'} <= calls)

    def test_prompt_omits_asset_audit_paths_but_keeps_selected_model_and_points(self):
        task = copy.deepcopy(TRIARM_TASKS['place_three_objects_tray_triarm'])
        context = json.loads(api.build_prompt(task).split('Task and robot context:\n', 1)[1])
        cup = context['task']['actor_list']['self.cup']
        self.assertEqual((cup['modelname'], cup['model_id']), ('021_cup', 0))
        self.assertEqual(cup['point_counts']['contact'], 4)
        self.assertNotIn('mesh_files', cup)
        self.assertNotIn('metadata_sources', cup)

    def test_model_callback_gets_original_flow_context_and_only_runs_once(self):
        calls = []
        def model(messages):
            calls.append(messages)
            context = json.loads(messages[-1]['content'].split('Task and robot context:\n', 1)[1])
            self.assertIn('current_code', context)
            self.assertIn('function_examples', context)
            self.assertEqual(context['task']['actor_list']['self.tray']['point_counts']['functional'], 2)
            return VALID
        with tempfile.TemporaryDirectory() as temp:
            result = api.generate_once(TRIARM_TASKS['place_three_objects_tray_triarm'], 'triarm_clean', Path(temp) / 'candidate.py', generator=model)
            self.assertEqual(len(calls), 1)
            self.assertEqual(result['validation'], 'static_only')
            self.assertFalse(result['simulation_run'])

    def test_asset_provenance_remains_in_audit_not_model_context(self):
        with tempfile.TemporaryDirectory() as temp:
            result = api.generate_once(TRIARM_TASKS['place_three_objects_tray_triarm'],
                                       'triarm_clean', Path(temp) / 'candidate.py', response=VALID)
            path = Path(result['audit_dir']) / 'asset_metadata.json'
            self.assertTrue(path.is_file())
            cup = json.loads(path.read_text())['self.cup']
            self.assertIn('021_cup/model_data0.json', cup['metadata_sources'])
            self.assertIn('visual', cup['mesh_files'])


if __name__ == '__main__':
    unittest.main()
