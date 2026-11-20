"""Real JSON/source ingestion; source fixtures are never simulation tasks."""
import copy
import importlib
import json
from pathlib import Path
import tempfile
import unittest


class TaskInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'envs').mkdir()
        self.path = self.root / 'task.json'

    def module(self):
        try:
            return importlib.import_module('code_gen.task_input')
        except ModuleNotFoundError as exc:
            if exc.name != 'code_gen.task_input':
                raise
            self.fail('Missing external task_info loader')

    def task(self, name='triarm_sort_parts'):
        # Only source parsing is permitted. Any import would fail deliberately.
        (self.root / 'envs' / (name + '.py')).write_text(
            'raise RuntimeError("Never execute environment fixture")\n'
            + 'class ' + name + ':\n    def load_actors(self):\n'
            '        self.red = create_actor(scene=self, pose=None, modelname="001_bottle", model_id=13)\n'
            '        self.blue = create_actor(scene=self, pose=None, modelname="021_cup", model_id=0)\n'
            '        self.green = create_actor(scene=self, pose=None, modelname="086_woodenblock", model_id=3)\n')
        return {'task_name': name, 'task_description': '三臂分别整理三个物体。',
                'current_code': 'class gpt_' + name + '(' + name + '):\n    def play_once(self):\n        pass\n',
                'actor_list': {'self.red': {'modelname': '001_bottle', 'model_id': 13},
                               'self.blue': {'modelname': '021_cup', 'model_id': 0},
                               'self.green': {'modelname': '086_woodenblock', 'model_id': 3}},
                'arm_roles': {'arm_0': 'red', 'arm_1': 'blue', 'arm_2': 'green'}}

    def load(self, task):
        self.path.write_text(json.dumps(task, ensure_ascii=False))
        return self.module().load_task_info(self.path, root=self.root)

    def test_two_unregistered_nontray_tasks_keep_original_fields_without_import(self):
        for name in ('triarm_sort_parts', 'triarm_clear_zones'):
            with self.subTest(name=name):
                task = self.task(name)
                actual = self.load(task)
                self.assertEqual(actual['task_name'], name)
                self.assertEqual(actual['task_description'], '三臂分别整理三个物体。')
                self.assertEqual(actual['current_code'], task['current_code'])
                self.assertEqual(actual['actor_list'], task['actor_list'])

    def test_multiple_objects_per_arm_and_input_not_mutated(self):
        task = self.task()
        task['arm_roles']['arm_0'] = ['red', 'blue']
        before = copy.deepcopy(task)
        result = self.load(task)
        self.assertEqual(result['arm_roles']['arm_0'], ['red', 'blue'])
        self.assertEqual(task, before)

    def test_missing_environment_or_wrong_class_rejected(self):
        task = self.task()
        path = self.root / 'envs/triarm_sort_parts.py'
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'environment'):
            self.load(task)
        path.write_text('class DifferentTask:\n    pass\n')
        with self.assertRaisesRegex(ValueError, 'class'):
            self.load(task)

    def test_malformed_roles_actors_helpers_and_task_names_rejected(self):
        base = self.task()
        bad_fields = [('arm_roles', {'arm_0': 'red', 'arm_1': 'blue'}),
                      ('arm_roles', {'arm_0': 'red', 'arm_1': 'blue', 'arm_2': 'missing'}),
                      ('arm_roles', {'arm_0': [], 'arm_1': 'blue', 'arm_2': 'green'}),
                      ('arm_roles', {'arm_0': 1, 'arm_1': 'blue', 'arm_2': 'green'}),
                      ('actor_list', []), ('actor_list', {'self.red()': {}}),
                      ('task_name', '../escape'), ('task_name', 'class'),
                      ('task_description', ''), ('task_helpers', ['check_success']),
                      ('current_code', 3)]
        for field, value in bad_fields:
            with self.subTest(field=field, value=value):
                task = copy.deepcopy(base)
                task[field] = value
                with self.assertRaises(ValueError):
                    self.load(task)

    def test_duplicate_json_keys_and_non_mapping_rejected(self):
        api = self.module()
        for content in ('{"task_name":"a", "task_name":"b"}', '[]'):
            self.path.write_text(content)
            with self.assertRaises(ValueError):
                api.load_task_info(self.path, root=self.root)


if __name__ == '__main__':
    unittest.main()
