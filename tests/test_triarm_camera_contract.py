import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.camera.camera import Camera


class FakeEntity:
    def __init__(self):
        self.pose = None

    def set_pose(self, pose):
        self.pose = pose


class FakeCamera:
    def __init__(self):
        self.entity = FakeEntity()
        self.picture_count = 0

    def take_picture(self):
        self.picture_count += 1

    def get_picture(self, name):
        if name == "Color":
            return np.ones((2, 2, 4), dtype=float)
        if name == "Position":
            return np.zeros((2, 2, 4), dtype=float)
        return np.zeros((2, 2, 4), dtype=np.uint32)

    def get_intrinsic_matrix(self):
        return np.eye(3)

    def get_extrinsic_matrix(self):
        return np.eye(4)

    def get_model_matrix(self):
        return np.eye(4)


def make_camera_manager():
    manager = object.__new__(Camera)
    manager.collect_wrist_camera = True
    manager.collect_third_wrist_camera = True
    manager.collect_head_camera = False
    manager.left_camera = FakeCamera()
    manager.right_camera = FakeCamera()
    manager.third_camera = FakeCamera()
    manager.static_camera_list = []
    manager.static_camera_name = []
    return manager


class TriarmCameraTest(unittest.TestCase):
    def test_update_and_capture_include_verified_piper_wrist_camera(self):
        manager = make_camera_manager()
        left_pose, right_pose, third_pose = object(), object(), object()

        manager.update_wrist_camera(left_pose, right_pose, third_pose)
        manager.update_picture()

        self.assertIs(left_pose, manager.left_camera.entity.pose)
        self.assertIs(right_pose, manager.right_camera.entity.pose)
        self.assertIs(third_pose, manager.third_camera.entity.pose)
        self.assertEqual(1, manager.third_camera.picture_count)

    def test_rgb_depth_segmentation_and_config_expose_third_camera_key(self):
        manager = make_camera_manager()

        self.assertIn("third_camera", manager.get_config())
        self.assertIn("third_camera", manager.get_rgb())
        self.assertIn("third_camera", manager.get_depth())
        self.assertIn("third_camera", manager.get_segmentation())


if __name__ == "__main__":
    unittest.main()
