"""The formal task must not load helpers from an old experiment directory."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class DependencyTests(unittest.TestCase):
    def test_runtime_imports_are_repository_local(self):
        program = '''
import sys, pathlib, json
root = pathlib.Path.cwd().resolve()
before = list(sys.path)
from envs.task_support.stack_blocks_triarm.factory_task import FactoryProbe
bad = []
for name, module in list(sys.modules.items()):
    filename = getattr(module, '__file__', None)
    if filename and '/robotwin-triarm/' in str(pathlib.Path(filename).resolve()):
        if not pathlib.Path(filename).resolve().is_relative_to(root): bad.append((name, filename))
assert not bad, bad
assert before == sys.path, (before, sys.path)
print('IMPORT_ISOLATION_OK')
'''
        result = subprocess.run([sys.executable, '-B', '-c', program], cwd=ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('IMPORT_ISOLATION_OK', result.stdout)

if __name__ == '__main__': unittest.main()
