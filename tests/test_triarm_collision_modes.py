import importlib.util
import inspect
from pathlib import Path
import unittest

path=Path(__file__).with_name('run_triarm_continuous.py')
spec=importlib.util.spec_from_file_location('collision_runner',path)
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)

class Modes(unittest.TestCase):
    def test_default_run_is_explicit_engineering(self):
        params=inspect.signature(r.run).parameters
        self.assertIn('mode',params)
        self.assertEqual(params['mode'].default,'engineering')

    def test_cli_engineering_defaults_to_environment_scope(self):
        args=r.parse_cli(['--seed','0','--output-dir','unused'])
        self.assertEqual(args.mode,'engineering');self.assertTrue(args.include_environment)

    def test_strict_remains_explicit_with_original_scope(self):
        args=r.parse_cli(['--seed','0','--output-dir','unused','--mode','strict'])
        self.assertEqual(args.mode,'strict');self.assertFalse(args.include_environment)

    def test_strict_environment_scope_still_available(self):
        args=r.parse_cli(['--seed','0','--output-dir','unused','--mode','strict','--include-environment'])
        self.assertTrue(args.include_environment)

    def test_unrecognized_mode_cannot_fall_back_to_pass(self):
        with self.assertRaises(SystemExit):r.parse_cli(['--seed','0','--output-dir','unused','--mode','loose'])

if __name__=='__main__':unittest.main()
