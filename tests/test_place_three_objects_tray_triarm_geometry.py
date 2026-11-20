import importlib.util
import math
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
GEOMETRY_PATH = ROOT / "envs" / "place_three_objects_tray_triarm_geometry.py"


def planar_transform(x=0.0, y=0.0, yaw=0.0):
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    return np.asarray(
        [
            [cosine, -sine, 0.0, x],
            [sine, cosine, 0.0, y],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def load_geometry():
    if not GEOMETRY_PATH.exists():
        raise ImportError(f"missing geometry module: {GEOMETRY_PATH}")
    spec = importlib.util.spec_from_file_location("triarm_tray_geometry", GEOMETRY_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TrayRegionGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometry = load_geometry()
        cls.object_half_extents = {
            "left": np.asarray([0.0345, 0.0340]),
            "center": np.asarray([0.0190, 0.0755]),
            "right": np.asarray([0.0435, 0.0435]),
        }

    def compute(self, tray_transform=None):
        return self.geometry.compute_tray_regions(
            np.eye(4) if tray_transform is None else tray_transform,
            tray_inner_half_extents=np.asarray([0.143, 0.103]),
            object_half_extents=self.object_half_extents,
            gap=0.012,
            clearance=0.006,
        )

    def test_translation_and_rotation_transform_all_region_centers_with_the_tray(self):
        identity = self.compute()
        moved = self.compute(planar_transform(0.4, -0.2, math.pi / 2))

        for name in ("left", "center", "right"):
            local = identity[name].local_center
            expected = np.asarray([0.4 - local[1], -0.2 + local[0]])
            np.testing.assert_allclose(expected, moved[name].world_center, atol=1e-9)
        self.assertLess(identity["left"].local_center[0], identity["center"].local_center[0])
        self.assertLess(identity["center"].local_center[0], identity["right"].local_center[0])

    def test_regions_are_inside_tray_nonoverlapping_and_large_enough(self):
        regions = self.compute()

        previous_max = -0.143
        for name in ("left", "center", "right"):
            region = regions[name]
            lower = region.local_center - region.half_extents
            upper = region.local_center + region.half_extents
            self.assertGreaterEqual(lower[0], -0.143)
            self.assertGreaterEqual(lower[1], -0.103)
            self.assertLessEqual(upper[0], 0.143)
            self.assertLessEqual(upper[1], 0.103)
            self.assertGreaterEqual(region.half_extents[0], self.object_half_extents[name][0])
            self.assertGreaterEqual(region.half_extents[1], self.object_half_extents[name][1])
            self.assertGreaterEqual(lower[0], previous_max)
            previous_max = upper[0]

    def test_full_footprint_must_fit_assigned_region_and_swapped_objects_fail(self):
        regions = self.compute()
        bottle_pose = planar_transform(*regions["left"].world_center, 0.0)
        cup_pose = planar_transform(*regions["right"].world_center, 0.0)
        block_pose = planar_transform(*regions["center"].world_center, 0.0)

        self.assertTrue(
            self.geometry.footprint_in_region(
                bottle_pose, self.object_half_extents["left"], regions["left"]
            )
        )
        self.assertTrue(
            self.geometry.footprint_in_region(
                cup_pose, self.object_half_extents["right"], regions["right"]
            )
        )
        self.assertTrue(
            self.geometry.footprint_in_region(
                block_pose, self.object_half_extents["center"], regions["center"]
            )
        )
        self.assertFalse(
            self.geometry.footprint_in_region(
                bottle_pose, self.object_half_extents["left"], regions["center"]
            )
        )
        self.assertFalse(
            self.geometry.footprint_in_region(
                cup_pose, self.object_half_extents["right"], regions["left"]
            )
        )
        self.assertFalse(
            self.geometry.footprint_in_region(
                block_pose, self.object_half_extents["center"], regions["right"]
            )
        )

    def test_impossible_object_layout_is_rejected_instead_of_widening_regions(self):
        too_large = {
            "left": np.asarray([0.08, 0.04]),
            "center": np.asarray([0.08, 0.04]),
            "right": np.asarray([0.08, 0.04]),
        }

        with self.assertRaisesRegex(ValueError, "fit.*tray"):
            self.geometry.compute_tray_regions(
                np.eye(4),
                tray_inner_half_extents=np.asarray([0.143, 0.103]),
                object_half_extents=too_large,
                gap=0.02,
                clearance=0.01,
            )


if __name__ == "__main__":
    unittest.main()
