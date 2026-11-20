import unittest
from unittest.mock import patch
from envs._base_task import Base_Task
from envs.sort_woodenblocks_triarm import sort_woodenblocks_triarm
from envs.place_three_objects_tray_triarm import place_three_objects_tray_triarm

class PandaCapabilityTests(unittest.TestCase):
    def test_old_mixed_robot_tasks_reject_before_creating_scene(self):
        with patch.object(Base_Task,'_init_task_env_',side_effect=AssertionError('Must reject before scene')):
            for cls in (sort_woodenblocks_triarm,place_three_objects_tray_triarm):
                with self.subTest(task=cls.__name__),self.assertRaisesRegex(NotImplementedError,'Panda'):
                    cls().setup_demo(robot_mode='tri_arm',robot_metadata={'embodiment':'franka_panda_triarm'})

if __name__=='__main__':unittest.main()
