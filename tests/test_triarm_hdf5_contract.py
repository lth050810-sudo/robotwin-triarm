import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.utils.pkl2hdf5 import create_xpolicylab_hdf5


class TriarmHdf5Test(unittest.TestCase):
    def test_converter_preserves_third_arm_joint_gripper_and_endpose(self):
        data = {
            "joint_action": {
                "left_arm": np.zeros((3, 6)),
                "left_gripper": np.zeros(3),
                "right_arm": np.zeros((3, 6)),
                "right_gripper": np.zeros(3),
                "arm_2": np.arange(18, dtype=float).reshape(3, 6),
                "arm_2_gripper": np.asarray([1.0, 0.0, 1.0]),
            },
            "endpose": {
                "left_endpose": np.zeros((3, 7)),
                "right_endpose": np.zeros((3, 7)),
                "arm_2_endpose": np.arange(21, dtype=float).reshape(3, 7),
            },
            "observation": {},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "triarm.hdf5"
            frame_count = create_xpolicylab_hdf5(data, path, ["instruction"], 15)
            with h5py.File(path, "r") as handle:
                self.assertEqual(2, frame_count)
                self.assertIn("arm_2_joint_states", handle["state"])
                self.assertIn("arm_2_ee_joint_states", handle["state"])
                self.assertIn("arm_2_ee_poses", handle["state"])
                np.testing.assert_allclose(
                    data["joint_action"]["arm_2"][:-1],
                    handle["state"]["arm_2_joint_states"][:],
                )


if __name__ == "__main__":
    unittest.main()
