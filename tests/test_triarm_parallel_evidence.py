import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from envs.robot.triarm_parallel_task import ParallelSortMixin
class Parent:
    def close_env(self,*args,**kwargs):self.closed+=1
class Task(ParallelSortMixin,Parent):pass

class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.task=Task();self.task.save_dir=self.temp.name;self.task.closed=0
        self.reset(0)
    def reset(self,episode):
        t=self.task;t.ep_num=episode;t._parallel_seed=episode;t.need_plan=True
        t._parallel_evidence_saved=False;t._parallel_schedules=[]
        t._motion_audit=NS(summary=lambda:{},rows=[])
    def files(self):return list(Path(self.temp.name).rglob('*.json'))
    def test_two_episodes_keep_both_evidence_files(self):
        self.task.close_env();before={p:p.read_bytes() for p in self.files()}
        self.reset(1);self.task.close_env();self.assertEqual(len(self.files()),2)
        for p,data in before.items():self.assertEqual(p.read_bytes(),data)
    def test_failed_attempt_retry_same_episode_preserves_both(self):
        self.task.close_env();self.reset(0);self.task.close_env();self.assertEqual(len(self.files()),2)
    def test_repeated_cleanup_does_not_rewrite_or_raise(self):
        self.task.close_env();before={p:p.read_bytes() for p in self.files()}
        self.task.close_env();self.assertEqual(self.task.closed,2)
        self.assertEqual({p:p.read_bytes() for p in self.files()},before)

if __name__=='__main__':unittest.main(verbosity=2)
