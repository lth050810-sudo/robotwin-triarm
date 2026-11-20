"""Generation-only contract: real parsing/config/files; no simulator or network."""
import ast
import copy
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TASK = 'place_three_objects_tray_triarm'
VALID = '''def play_once(self):
    a = ArmTag("arm_0")
    b = ArmTag("arm_1")
    c = ArmTag("arm_2")
    if not self.move(self.grasp_actor(self.bottle, a)):
        return
    if not self.move(self.grasp_actor(self.cup, b)):
        return
    if not self.move(self.grasp_actor(self.block, c)):
        return
'''


class GenerationContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = None
        try:
            cls.module = importlib.import_module('code_gen.triarm_generation')
        except ModuleNotFoundError as exc:
            if exc.name != 'code_gen.triarm_generation':
                raise

    def api(self):
        self.assertIsNotNone(self.module, 'Missing generation-only three-arm pipeline')
        return self.module

    def task(self):
        from code_gen.task_info import TRIARM_TASKS
        return copy.deepcopy(TRIARM_TASKS[TASK])

    def test_prompt_uses_actual_three_arm_layout_and_preserves_task(self):
        api = self.api()
        task = self.task()
        before = copy.deepcopy(task)
        prompt = api.build_prompt(task, 'triarm_clean')
        for value in ('arm_0', 'arm_1', 'arm_2', 'franka-panda', 'panda_0', 'panda_1', 'panda_2', 'bottle', 'cup', 'block'):
            self.assertIn(value, prompt)
        self.assertEqual(task, before)

    def test_dual_config_rejected_without_generation(self):
        api = self.api()
        with self.assertRaisesRegex(ValueError, 'tri_arm'):
            api.build_prompt(self.task(), 'demo_clean')

    def test_prompt_preserves_actual_api_default_values(self):
        api = self.api()
        context = json.loads(api.build_prompt(self.task()).split('Task and robot context:\n', 1)[1])
        args = ast.parse('def method' + context['api_signatures']['move_by_displacement'] + ':\n    pass').body[0].args
        values = {arg.arg: ast.literal_eval(default) for arg, default in zip(args.args[-len(args.defaults):], args.defaults)}
        self.assertEqual(values, {'x': 0.0, 'y': 0.0, 'z': 0.0, 'quat': None, 'move_axis': 'world'})
        args = ast.parse('def method' + context['api_signatures']['open_gripper'] + ':\n    pass').body[0].args
        self.assertEqual(ast.literal_eval(args.defaults[-1]), 1.0)

    def test_prompt_preserves_keyword_only_and_unevaluated_expression_defaults(self):
        api = self.api()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'envs').mkdir()
            (root / 'envs/_base_task.py').write_text((ROOT / 'envs/_base_task.py').read_text())
            # This expression is deliberately undefined: rendering must not evaluate it.
            (root / 'envs' / (TASK + '.py')).write_text(
                (ROOT / 'envs' / (TASK + '.py')).read_text() +
                '\n    def target(self, value=unresolved_default(), *, retries=3, enabled=True):\n        pass\n')
            task = self.task()
            task['task_helpers'] = ['target']
            with patch.object(api, 'ROOT', root):
                context = json.loads(api.build_prompt(task).split('Task and robot context:\n', 1)[1])
            args = ast.parse('def method' + context['api_signatures']['target'] + ':\n    pass').body[0].args
            self.assertEqual(ast.unparse(args.defaults[0]), 'unresolved_default()')
            self.assertEqual([ast.literal_eval(d) for d in args.kw_defaults], [3, True])

    def test_arm_unpacking_rebinding_is_rejected(self):
        api = self.api()
        for statement in ('c, = (a,)', '[c] = [a]', '(x, (c,)) = (0, (a,))',
                          'x, *c = (0, a)', 'c = a'):
            with self.subTest(statement=statement):
                candidate = VALID.replace('    if not self.move', '    ' + statement + '\n    if not self.move', 1)
                with self.assertRaisesRegex(ValueError, 'arm variable'):
                    api.validate_response(candidate, self.task())

    def test_other_arm_binding_forms_are_rejected(self):
        api = self.api()
        for statement in ('c += a', 'c: object = a', '(c := a)', 'del c',
                          'for c in (a,):\n        pass',
                          'with manager() as c:\n        pass',
                          'values = [c for c in (a,)]'):
            with self.subTest(statement=statement):
                candidate = VALID.replace('    if not self.move', '    ' + statement + '\n    if not self.move', 1)
                with self.assertRaisesRegex(ValueError, 'arm variable'):
                    api.validate_response(candidate, self.task())

    def test_unrelated_unpacking_does_not_block_valid_three_arm_code(self):
        api = self.api()
        candidate = VALID.replace('    if not self.move', '    x, y = (0, 1)\n    if not self.move', 1)
        code = api.validate_response(candidate, self.task())
        compile(code, '<candidate>', 'exec')

    def test_missing_or_invalid_roles_rejected(self):
        api = self.api()
        for roles in ({'arm_0': 'bottle'}, {'left': 'bottle', 'arm_1': 'cup', 'arm_2': 'block'}):
            with self.subTest(roles=roles):
                task = self.task()
                task['arm_roles'] = roles
                with self.assertRaises(ValueError):
                    api.build_prompt(task, 'triarm_clean')

    def test_valid_function_wrapped_and_compiled_not_executed(self):
        api = self.api()
        code = api.validate_response('```python\n' + VALID + '```', self.task())
        tree = ast.parse(code)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        self.assertEqual(cls.name, 'gpt_' + TASK)
        self.assertEqual([n.name for n in cls.body], ['play_once'])
        compile(code, '<candidate>', 'exec')

    def test_reject_bad_code_and_missing_third_action(self):
        api = self.api()
        invalid = [
            '', 'def play_once(self):\n  (',
            VALID.replace('arm_2', 'left'), VALID.replace('arm_2', 'arm_3'),
            VALID.replace('    if not self.move(self.grasp_actor(self.block, c)):\n        return\n', ''),
            VALID.replace('self.grasp_actor(self.block, c)', 'self.nonexistent(self.block, c)'),
            VALID.replace('self.grasp_actor(self.block, c)', 'self.grasp_actor(self.block, c, invented=1)'),
            VALID + '\ndef check_success(self):\n    return True\n',
            VALID + '    self.plan_success = True\n',
            'import os\n' + VALID,
            VALID.replace('ArmTag("arm_2")', 'ArmTag(tag)'),
        ]
        for candidate in invalid:
            with self.subTest(candidate=candidate):
                with self.assertRaises(ValueError):
                    api.validate_response(candidate, self.task())

    def test_refuses_overwrite_and_no_artifact_for_invalid_candidate(self):
        api = self.api()
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'candidate.py'
            api.generate_once(self.task(), 'triarm_clean', out, response=VALID)
            before = out.read_bytes()
            with self.assertRaises(FileExistsError):
                api.generate_once(self.task(), 'triarm_clean', out, response=VALID)
            self.assertEqual(out.read_bytes(), before)
            bad = Path(temp) / 'bad.py'
            with self.assertRaises(ValueError):
                api.generate_once(self.task(), 'triarm_clean', bad, response='bad code')
            self.assertFalse(bad.exists())

    def test_model_boundary_receives_real_context(self):
        api = self.api()
        captured = []
        def model(messages):
            captured.extend(messages)
            return VALID
        with tempfile.TemporaryDirectory() as temp:
            result = api.generate_once(self.task(), 'triarm_clean', Path(temp) / 'out.py', generator=model)
            self.assertFalse(result['simulation_run'])
            self.assertEqual(result['validation'], 'static_only')
            self.assertEqual(result['arms_with_action_calls'], ['arm_0', 'arm_1', 'arm_2'])
            self.assertIn('franka-panda', captured[-1]['content'])
            self.assertTrue(Path(result['output']).is_file())

    def test_generation_entrypoints_never_import_simulation(self):
        self.api()
        # Import guards are in a child process: fail even on a simulator import,
        # before it could initialize a scene. No generated source is imported.
        script = '''
import importlib.abc, runpy, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('envs', 'sapien', 'curobo', 'mplib', 'openai'):
            raise AssertionError('Forbidden import: ' + fullname)
sys.meta_path.insert(0, Guard())
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name='__main__')
'''
        with tempfile.TemporaryDirectory() as temp:
            response = Path(temp) / 'response.txt'
            response.write_text(VALID)
            for entry in ('task_generation_simple.py', 'task_generation.py', 'task_generation_mm.py'):
                with self.subTest(entry=entry):
                    output = Path(temp) / (entry + '.out.py')
                    proc = subprocess.run([sys.executable, '-c', script, str(ROOT / 'code_gen' / entry),
                        TASK, '--task-config', 'triarm_clean', '--response-file', str(response),
                        '--output', str(output)], cwd=ROOT, capture_output=True, text=True,
                        env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}, timeout=30)
                    self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                    self.assertTrue(output.exists())
                    self.assertIn('static_only', proc.stdout)

    def test_cli_rejects_dual_task_and_unknown_task_without_output(self):
        self.api()
        with tempfile.TemporaryDirectory() as temp:
            response = Path(temp) / 'response.txt'
            response.write_text(VALID)
            output = Path(temp) / 'out.py'
            for task in ('pick_dual_bottles', '../../envs/_base_task'):
                proc = subprocess.run([sys.executable, str(ROOT / 'code_gen/task_generation_simple.py'),
                    task, '--response-file', str(response), '--output', str(output)],
                    capture_output=True, text=True, timeout=30)
                self.assertNotEqual(proc.returncode, 0)
                self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
