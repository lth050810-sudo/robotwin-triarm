"""Test the baseline runner's metadata, not the expensive simulator.

The real runner writes JSON; only scene setup and RNG dependencies are isolated.
Native MPLib warning behavior is additionally checked in a fresh real process.
"""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).with_name('run_triarm_coordination_acceptance.py')
spec = importlib.util.spec_from_file_location('stage6_acceptance_under_test', SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class TestAcceptanceSeedMetadata(unittest.TestCase):
    def capture(self, seed, setup_failure=False, warning=None):
        class SceneStub:
            def setup_demo(self, **args):
                if setup_failure:
                    raise RuntimeError('intentional setup failure')

            @property
            def bottle(self):
                raise RuntimeError('stop fixture after RNG setup')

            def close_env(self):
                pass

        def native_seed(value):
            if warning:
                os.write(2, warning.encode())

        modules = {
            'numpy': types.SimpleNamespace(random=types.SimpleNamespace(seed=lambda value: None)),
            'torch': types.SimpleNamespace(manual_seed=lambda value: None),
            'mplib': types.SimpleNamespace(set_global_seed=native_seed),
            'scripts.eval_policy_xpolicylab': types.SimpleNamespace(load_task_args=lambda args: ({}, None)),
            'envs.place_three_objects_tray_triarm': types.SimpleNamespace(place_three_objects_tray_triarm=SceneStub),
        }
        with tempfile.TemporaryDirectory() as directory:
            cli = types.SimpleNamespace(mode='baseline', seed=1, solver_seed=seed,
                                        output_dir=Path(directory))
            with patch.dict('sys.modules', modules), \
                 patch.object(runner.importlib.metadata, 'version', return_value='fixture'), \
                 patch.object(runner.random, 'seed'), \
                 patch.object(runner.sys, 'path', list(runner.sys.path)):
                self.assertEqual(runner.run_seed(cli), 1)  # intentionally no expert rollout
            return json.loads((Path(directory) / 'result.json').read_text())

    def test_zero_seed_warning_records_observed_ompl_coercion(self):
        result = self.capture(0, warning='Random generator seed cannot be 0. Using 1 instead.\n')
        row = result['solver_rng_control']['mplib']
        self.assertIsInstance(row, dict)
        self.assertEqual(row['requested'], 0)
        self.assertEqual(row['passed_to_api'], 0)
        self.assertIsNone(row['effective'])  # no claim about every MPLib RNG
        self.assertEqual(row['ompl_effective'], 1)
        self.assertIn('existing planner RNG states unverified', row['ompl_effective_scope'])
        self.assertIn('Using 1 instead', row['native_warning'])

    def test_positive_seed_does_not_invent_unqueried_backend_state(self):
        row = self.capture(7)['solver_rng_control']['mplib']
        self.assertIsInstance(row, dict)
        self.assertEqual(row['passed_to_api'], 7)
        self.assertIsNone(row['effective'])
        self.assertIsNone(row['ompl_effective'])
        self.assertEqual(row['status'], 'applied_not_queryable')

    def test_setup_failure_reports_solver_seeds_not_applied(self):
        result = self.capture(0, setup_failure=True)
        self.assertIn('solver_rng_control', result)
        for name in ('python', 'numpy', 'torch', 'mplib'):
            self.assertEqual(result['solver_rng_control'][name]['status'], 'not_applied')
            self.assertIsNone(result['solver_rng_control'][name]['effective'])
        self.assertEqual(result['environment_seed'], 1)
        self.assertFalse(result['setup_completed'])

    def test_absent_warning_does_not_guess_zero_coercion(self):
        row = self.capture(0)['solver_rng_control']['mplib']
        self.assertIsInstance(row, dict)
        self.assertIsNone(row['ompl_effective'])
        self.assertEqual(row['native_warning'], '')


if __name__ == '__main__':
    unittest.main(verbosity=2)
