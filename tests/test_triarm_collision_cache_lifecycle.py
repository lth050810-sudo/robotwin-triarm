"""Scene ownership must end outside per-physics collision queries."""
import unittest,weakref
from envs._base_task import Base_Task

class SceneToken:pass
class SetupBoundary(Exception):pass

class CacheLifecycleTests(unittest.TestCase):
    def attach_old_cache(self,task):
        old=SceneToken();reference=weakref.ref(old)
        task._runtime_collision_geometry=(old,(),object())
        # Both actual query caches own the scene. Releasing only one merely
        # moves final native-resource destruction into the other query layer.
        task._runtime_shape_converter=(old,object())
        return reference

    def test_close_releases_previous_scene_before_close_hook(self):
        task=Base_Task();reference=self.attach_old_cache(task);observed=[]
        task.close=lambda:observed.append(reference() is None)
        task.close_env()
        self.assertEqual(observed,[True])
        self.assertIsNone(reference())

    def test_reinitialize_discards_previous_scene_before_scene_setup(self):
        task=Base_Task();reference=self.attach_old_cache(task);observed=[]
        def setup():
            observed.append(reference() is None)
            raise SetupBoundary()
        task.setup_scene=setup
        with self.assertRaises(SetupBoundary):
            task._init_task_env_(domain_randomization={},robot_mode='tri_arm')
        self.assertEqual(observed,[True])
        self.assertIsNone(reference())

    def test_legacy_close_without_cache_keeps_close_hook(self):
        task=Base_Task();calls=[];task.close=lambda:calls.append('closed')
        task.close_env()
        self.assertEqual(calls,['closed'])

if __name__=='__main__':unittest.main()
