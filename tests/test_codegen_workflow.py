import ast
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from code_gen import triarm_generation as api
from code_gen.task_info import TRIARM_TASKS
from test_codegen_triarm import VALID

ROOT = Path(__file__).resolve().parents[1]


class CandidateChecks(unittest.TestCase):
    def task(self):
        return copy.deepcopy(TRIARM_TASKS['place_three_objects_tray_triarm'])

    def test_unknown_actor_and_wrong_arm_role_rejected(self):
        for source in (VALID.replace('self.block', 'self.missing'),
                       VALID.replace('self.block, c', 'self.cup, c')):
            with self.subTest(source=source), self.assertRaises(ValueError):
                api.validate_response(source, self.task())

    def test_unguarded_moves_and_duplicate_arm_groups_rejected(self):
        for source in (VALID.replace('    if not self.move(self.grasp_actor(self.block, c)):\n        return',
                                    '    self.move(self.grasp_actor(self.block, c))'),
                       VALID.replace('self.grasp_actor(self.block, c))',
                                     'self.grasp_actor(self.block, c), self.open_gripper(c))')):
            with self.subTest(source=source), self.assertRaises(ValueError):
                api.validate_response(source, self.task())

    def test_actor_mutators_dynamic_calls_and_unknown_state_rejected(self):
        for expression in ('self.block.set_pose(None)', 'self.robot.set_gripper(None)',
                           'self.info.clear()', 'getattr(self, "check_success")()',
                           'np.load("untrusted.npy")', 'self.unknown_state'):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                api.validate_response(VALID + '    ' + expression + '\n', self.task())

    def test_selected_model_point_bounds_enforced(self):
        for call in ('self.grasp_actor(self.cup, b, contact_point_id=4)',
                     'self.grasp_actor(self.cup, b, contact_point_id=-1)',
                     'self.grasp_actor(self.cup, b, contact_point_id=True)'):
            with self.subTest(call=call), self.assertRaises(ValueError):
                api.validate_response(VALID.replace('self.grasp_actor(self.cup, b)', call), self.task())
        with self.assertRaises(ValueError):
            api.validate_response(VALID + '    goal = self.cup.get_functional_point(9)\n', self.task())

    def test_valid_roles_point_queries_and_simultaneous_groups_accepted(self):
        source = VALID.replace('self.grasp_actor(self.cup, b)', 'self.grasp_actor(self.cup, b, contact_point_id=0)')
        source += '    goal = self.cup.get_functional_point(0, "pose")\n'
        source += '    if not self.move(self.open_gripper(a), self.open_gripper(b), self.open_gripper(c)):\n        return\n'
        code = api.validate_response(source, self.task())
        compile(code, '<static>', 'exec')


class WorkflowOutputTests(unittest.TestCase):
    def test_success_keeps_original_response_context_and_static_report(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'candidate.py'
            result = api.generate_once(TRIARM_TASKS['place_three_objects_tray_triarm'], 'triarm_clean', output, response=VALID)
            audit = Path(str(output) + '.audit')
            self.assertTrue(audit.is_dir())
            self.assertEqual((audit / 'response.txt').read_text(), VALID)
            context = json.loads((audit / 'context.json').read_text())
            self.assertEqual(context['task']['arm_roles']['arm_2'], 'block')
            report = json.loads((audit / 'report.json').read_text())
            self.assertEqual(report['status'], 'passed')
            self.assertEqual(report['source'], 'supplied_response')
            self.assertFalse(report['simulation_run'])
            self.assertEqual(report['sha256'], result['sha256'])

    def test_rejected_response_recorded_without_candidate_and_no_retry(self):
        calls = []
        def bad_model(messages):
            calls.append(messages)
            return 'invalid python'
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'candidate.py'
            with self.assertRaises(ValueError):
                api.generate_once(TRIARM_TASKS['place_three_objects_tray_triarm'], 'triarm_clean', output, generator=bad_model)
            self.assertEqual(len(calls), 1)
            self.assertFalse(output.exists())
            path = Path(str(output) + '.audit/report.json')
            self.assertTrue(path.is_file())
            self.assertEqual(json.loads(path.read_text())['status'], 'rejected')

    def test_existing_audit_directory_prevents_model_request(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'candidate.py'
            Path(str(output) + '.audit').mkdir()
            with self.assertRaises(FileExistsError):
                api.generate_once(TRIARM_TASKS['place_three_objects_tray_triarm'], 'triarm_clean', output,
                                  generator=lambda messages: self.fail('Must reject before model call'))


class ExternalCliTests(unittest.TestCase):
    def test_two_unregistered_nontray_sources_work_offline_with_guards(self):
        # Isolated source fixtures only, never placed into the real envs tree.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(ROOT / 'code_gen', root / 'code_gen', ignore=shutil.ignore_patterns('__pycache__', 'gpt_agent.py'))
            (root / 'envs').mkdir()
            shutil.copy2(ROOT / 'envs/_base_task.py', root / 'envs/_base_task.py')
            (root / 'envs/utils').mkdir()
            shutil.copy2(ROOT / 'envs/utils/actor_utils.py', root / 'envs/utils/actor_utils.py')
            for name in ('scripts', 'env_cfg', 'assets'):
                (root / name).symlink_to((ROOT / name).resolve(), target_is_directory=True)
            guard = '''import importlib.abc, runpy, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('envs', 'sapien', 'curobo', 'mplib', 'openai'):
            raise AssertionError('Forbidden import: ' + fullname)
def audit(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo'):
        raise AssertionError('Network forbidden')
sys.meta_path.insert(0, Guard())
sys.addaudithook(audit)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
'''
            for task_name in ('triarm_sort_parts', 'triarm_clear_zones'):
                (root / 'envs' / (task_name + '.py')).write_text(
                    'raise RuntimeError("Environment must never execute")\nclass ' + task_name + ':\n'
                    '    def load_actors(self):\n'
                    '        self.bottle = create_actor(scene=self, pose=None, modelname="001_bottle", model_id=13)\n'
                    '        self.cup = create_actor(scene=self, pose=None, modelname="021_cup", model_id=0)\n'
                    '        self.block = create_actor(scene=self, pose=None, modelname="086_woodenblock", model_id=3)\n')
                task = copy.deepcopy(TRIARM_TASKS['place_three_objects_tray_triarm'])
                task.update(task_name=task_name, task_helpers=[], task_description='Three arms move bottle, cup and block into separate goal zones.')
                task['actor_list'].pop('self.tray')
                path = root / (task_name + '.json')
                path.write_text(json.dumps(task))
                response = root / 'response.txt'
                response.write_text(VALID)
                output = root / (task_name + '.py')
                command = [sys.executable, '-B', '-c', guard, str(root / 'code_gen/task_generation_simple.py'),
                           '--task-info', str(path), '--response-file', str(response), '--output', str(output)]
                proc = subprocess.run(command, capture_output=True, text=True, timeout=30,
                                      env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'CUDA_VISIBLE_DEVICES': ''})
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertTrue(output.exists())
                cls = next(n for n in ast.parse(output.read_text()).body if isinstance(n, ast.ClassDef))
                self.assertEqual(cls.bases[0].id, task_name)
                self.assertIn('static_only', proc.stdout)

    def test_mixed_registered_and_external_task_selection_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'task.json'
            path.write_text(json.dumps(TRIARM_TASKS['place_three_objects_tray_triarm']))
            output = Path(temp) / 'candidate.py'
            proc = subprocess.run([sys.executable, '-B', str(ROOT / 'code_gen/task_generation_simple.py'),
                                   'place_three_objects_tray_triarm', '--task-info', str(path), '--output', str(output)],
                                  capture_output=True, text=True, timeout=30)
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
