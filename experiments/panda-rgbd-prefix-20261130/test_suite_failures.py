import json, tempfile, unittest
from pathlib import Path
from suite import run_one_case


class SuiteFailureTests(unittest.TestCase):
    def run_case(self,root,index,runner,inputs=None):
        case=dict(id=f'case-{index}',layout_seed=1,repeat=index,slot=0)
        return run_one_case(case,root/'experiment',root/'source',root,inputs or {},runner=runner)

    def test_launcher_exception_records_failure_and_next_case_still_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def fail(*args,**kwargs):raise OSError('deliberate launch failure')
            rows=[self.run_case(root,i,fail) for i in (1,2)]
            self.assertEqual(len(rows),2)
            self.assertTrue(all(not r['qualified'] and 'launch failure' in r['infrastructure_error'] for r in rows))
            self.assertTrue((root/'runs/case-2/launch-result.json').exists())

    def test_truncated_result_is_retained_as_infrastructure_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def bad_result(cmd,**kwargs):
                out=Path(cmd[cmd.index('--output')+1]);out.mkdir();(out/'result.json').write_text('{')
                return type('Exit',(),{'returncode':0})()
            row=self.run_case(root,1,bad_result)
            self.assertFalse(row['qualified']);self.assertIn('JSONDecodeError',row['infrastructure_error'])
            self.assertEqual((root/'runs/case-1/attempt/result.json').read_text(),'{')

    def test_nonzero_launch_cannot_be_overridden_by_success_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def success_file(cmd,**kwargs):
                if '--output' in cmd:
                    out=Path(cmd[cmd.index('--output')+1]);out.mkdir()
                    (out/'result.json').write_text(json.dumps({'qualified':True}));(out/'gate.json').write_text('{}')
                    return type('Exit',(),{'returncode':1})()
                return type('Exit',(),{'returncode':0})()
            row=self.run_case(root,1,success_file)
            self.assertEqual(row['audit_exit_code'],0);self.assertFalse(row['qualified'])

    def test_missing_registered_file_is_failure_not_uncaught_exception(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def exit_one(*args,**kwargs):return type('Exit',(),{'returncode':1})()
            row=self.run_case(root,1,exit_one,{str(root/'missing'):'abc'})
            self.assertFalse(row['inputs_unchanged']);self.assertFalse(row['qualified'])
            self.assertIn('FileNotFoundError',row['infrastructure_error'])


if __name__=='__main__':unittest.main()
