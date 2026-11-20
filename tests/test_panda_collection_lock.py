import subprocess,sys,tempfile,unittest
from pathlib import Path
from envs.task_support.stack_blocks_triarm import collection_lock as lock

CHILD='''import runpy,sys
scope=runpy.run_path(sys.argv[1])['panda_collection_slot']
try:
 with scope(sys.argv[2]):print('acquired')
except RuntimeError:
 sys.exit(73)
'''


class SerialCollectionTests(unittest.TestCase):
    def test_other_process_is_refused_and_next_run_can_acquire(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'collector.lock'
            with lock.panda_collection_slot(path):
                child=subprocess.run([sys.executable,'-c',CHILD,lock.__file__,str(path)],capture_output=True,text=True)
                self.assertEqual(child.returncode,73,child.stderr)
            child=subprocess.run([sys.executable,'-c',CHILD,lock.__file__,str(path)],capture_output=True,text=True)
            self.assertEqual(child.returncode,0,child.stderr)
            self.assertIn('acquired',child.stdout)

    def test_exception_releases_slot_without_deleting_lock_inode(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'collector.lock'
            with self.assertRaisesRegex(ValueError,'original'):
                with lock.panda_collection_slot(path):raise ValueError('original')
            inode=path.stat().st_ino
            with lock.panda_collection_slot(path):self.assertEqual(path.stat().st_ino,inode)

    def test_symlink_cannot_redirect_the_global_slot(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);target=root/'existing';target.write_bytes(b'unchanged')
            link=root/'collector.lock';link.symlink_to(target)
            with self.assertRaises(OSError):
                with lock.panda_collection_slot(link):self.fail('redirected lock acquired')
            self.assertEqual(target.read_bytes(),b'unchanged')

if __name__=='__main__':unittest.main()
