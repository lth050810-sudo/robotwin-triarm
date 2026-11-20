"""Tray-local placement geometry for the tri-arm tray task.

The first two axes of each input transform describe the corresponding
support plane. Keeping this module independent from SAPIEN makes region
semantics and full-footprint containment deterministic and unit-testable.
"""

from typing import Mapping, NamedTuple

import numpy as np


REGION_ORDER = ("left", "center", "right")


class TrayRegion(NamedTuple):
    name: str
    tray_transform: np.ndarray
    local_center: np.ndarray
    half_extents: np.ndarray
    world_center: np.ndarray


def _positive_pair(value, name):
    pair = np.asarray(value, dtype=float)
    if pair.shape != (2,) or not np.isfinite(pair).all() or np.any(pair <= 0):
        raise ValueError(f"{name} must contain two positive finite values")
    return pair


def _transform(value, name):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite 4x4 transform")
    if not np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=1e-5):
        raise ValueError(f"{name} rotation must be rigid")
    return matrix


def compute_tray_regions(
    tray_transform,
    tray_inner_half_extents,
    object_half_extents: Mapping[str, np.ndarray],
    gap=0.012,
    clearance=0.006,
):
    """Return three non-overlapping, object-sized regions in tray coordinates."""

    tray_transform = _transform(tray_transform, "tray_transform")
    inner = _positive_pair(tray_inner_half_extents, "tray_inner_half_extents")
    gap = float(gap)
    clearance = float(clearance)
    if gap < 0 or clearance < 0 or not np.isfinite([gap, clearance]).all():
        raise ValueError("gap and clearance must be finite and non-negative")
    if set(object_half_extents) != set(REGION_ORDER):
        raise ValueError(f"object_half_extents must define {REGION_ORDER}")

    region_half_extents = {
        name: _positive_pair(object_half_extents[name], f"{name} object_half_extents")
        + clearance
        for name in REGION_ORDER
    }
    for name, half_extents in region_half_extents.items():
        if half_extents[1] > inner[1]:
            raise ValueError(f"{name} object cannot fit within tray inner width")

    required_span = sum(2.0 * value[0] for value in region_half_extents.values())
    required_span += gap * (len(REGION_ORDER) - 1)
    available_span = 2.0 * inner[0]
    if required_span > available_span + 1e-12:
        raise ValueError("objects and gaps cannot fit within tray inner length")

    edge_margin = (available_span - required_span) / 2.0
    cursor = -inner[0] + edge_margin
    regions = {}
    for name in REGION_ORDER:
        half_extents = region_half_extents[name]
        local_center = np.asarray([cursor + half_extents[0], 0.0], dtype=float)
        homogeneous = np.asarray([local_center[0], local_center[1], 0.0, 1.0])
        world_center = (tray_transform @ homogeneous)[:2]
        regions[name] = TrayRegion(
            name=name,
            tray_transform=tray_transform.copy(),
            local_center=local_center,
            half_extents=half_extents,
            world_center=world_center,
        )
        cursor += 2.0 * half_extents[0] + gap
    return regions


def footprint_in_region(actor_transform, actor_half_extents, region, tolerance=1e-6):
    """Return true only when every footprint corner lies in the assigned region."""

    actor_transform = _transform(actor_transform, "actor_transform")
    half_extents = _positive_pair(actor_half_extents, "actor_half_extents")
    tolerance = float(tolerance)
    if tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and non-negative")

    corners = np.asarray(
        [
            [-half_extents[0], -half_extents[1], 0.0, 1.0],
            [-half_extents[0], half_extents[1], 0.0, 1.0],
            [half_extents[0], -half_extents[1], 0.0, 1.0],
            [half_extents[0], half_extents[1], 0.0, 1.0],
        ]
    )
    world_corners = (actor_transform @ corners.T).T
    tray_local = (np.linalg.inv(region.tray_transform) @ world_corners.T).T[:, :2]
    lower = region.local_center - region.half_extents - tolerance
    upper = region.local_center + region.half_extents + tolerance
    return bool(np.all(tray_local >= lower) and np.all(tray_local <= upper))
