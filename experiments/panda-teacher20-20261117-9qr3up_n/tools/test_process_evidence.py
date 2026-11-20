import json,sys,tempfile,unittest
from pathlib import Path
from process_evidence import run_recorded

class ProcessTests(unittest.TestCase):
    def invoke(self,command,timeout=2):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            code=run_recorded(command,root/'log',root/'exit.json',cwd=root,env=None,timeout_s=timeout)
            return code,json.loads((root/'exit.json').read_text())
    def test_nonzero_exit_preserved(self):
        code,evidence=self.invoke([sys.executable,'-c','raise SystemExit(7)'])
        self.assertEqual(code,7);self.assertEqual(evidence['returncode'],7);self.assertFalse(evidence['timed_out'])
    def test_timeout_has_terminal_evidence(self):
        code,evidence=self.invoke([sys.executable,'-c','import time;time.sleep(10)'],.05)
        self.assertNotEqual(code,0);self.assertTrue(evidence['timed_out']);self.assertIsNotNone(evidence['returncode'])
    def test_launch_error_has_terminal_evidence(self):
        code,evidence=self.invoke(['/definitely/not/a/program'])
        self.assertNotEqual(code,0);self.assertTrue(evidence['error']);self.assertIsNone(evidence['pid'])
    def test_timeout_is_failure_even_if_child_exits_zero(self):
        code,evidence=self.invoke([sys.executable,'-c','import signal,time;signal.signal(signal.SIGTERM,lambda *a:exit(0));time.sleep(10)'],.2)
        self.assertEqual(evidence['returncode'],0);self.assertTrue(evidence['timed_out']);self.assertNotEqual(code,0)

if __name__=='__main__':unittest.main()
