import importlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

class RunnerTests(unittest.TestCase):
    def runner(self):
        try:return importlib.import_module('scripts.test_task')
        except ModuleNotFoundError as exc:self.fail(str(exc))
    def test_existing_output_is_never_reused(self):
        module=self.runner()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'keep.txt').write_text('original')
            with self.assertRaises(FileExistsError):module.reserve_output(p)
            self.assertEqual((p/'keep.txt').read_text(),'original')
            out=module.reserve_output(p/'new')
            self.assertTrue(out.is_dir())
    def test_invalid_seed_lists_reject_before_output_creation(self):
        module=self.runner()
        for seeds in ([],[0,0],[-1],[True],[1.5]):
            with self.subTest(seeds=seeds),self.assertRaises(ValueError):module.validate_seeds(seeds)
        self.assertEqual(module.validate_seeds([0,1,2]),[0,1,2])
    def test_nonzero_or_missing_unfinalized_result_never_reports_pass(self):
        module=self.runner()
        good=dict(passed=True,finalized=True,full_task_passed=True,task_success_predicate=True,seed=0)
        self.assertTrue(module.result_accepted(good,0,0,'full'))
        for changed,code in [({'passed':False},0),({'finalized':False},0),({'seed':1},0),
                             ({'task_success_predicate':False},0),({},1),({'finalization_errors':[{}]},0)]:
            self.assertFalse(module.result_accepted(dict(good,**changed),code,0,'full'))
        self.assertFalse(module.result_accepted({},0,0,'full'))
    def test_help_runs_without_starting_simulation(self):
        module=self.runner()
        proc=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/test_task.py'),'--help'],capture_output=True,text=True)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertIn('--output-root',proc.stdout)
    def test_cleanup_attempts_close_after_video_failure(self):
        try: module=importlib.import_module('envs.task_support.stack_blocks_triarm.recording')
        except ModuleNotFoundError as exc:self.fail(str(exc))
        class Task:
            closed=False
            def finish_video(self):raise RuntimeError('encoder failed')
            def close_env(self):self.closed=True
        task=Task();report={'passed':True}
        module.finish_resources(task,report)
        self.assertTrue(task.closed)
        self.assertFalse(report['passed'])
        self.assertEqual(report['finalization_errors'][0]['stage'],'video')

if __name__=='__main__':unittest.main()
