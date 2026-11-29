"""Task-local, dimension-scaled RoboFactory criteria; no control side effects."""
from dataclasses import dataclass, asdict
import math
import numpy as np
from .stack_support import matrix

REFERENCE_COMMIT = '37426a4c67cd307dbff8009c95080975105e0b51'


@dataclass(frozen=True)
class FactorySpec:
    side_m: float = .05
    observation_s: float = .5
    valid_tail_s: float = .2

    def __post_init__(self):
        if (not all(math.isfinite(x) for x in
                    (self.side_m, self.observation_s, self.valid_tail_s))
                or self.side_m <= 0 or not 0 < self.valid_tail_s <= self.observation_s):
            raise ValueError('Invalid task-local stacking specification')

    @property
    def xy_limit_m(self):
        return math.sqrt(2) * self.side_m / 2 + self.z_tolerance_m

    @property
    def z_tolerance_m(self):
        return self.side_m / 8

    @property
    def goal_radius_m(self):
        return self.side_m * 3

    def parameters(self):
        return dict(asdict(self), xy_limit_m=self.xy_limit_m,
                    z_tolerance_m=self.z_tolerance_m, goal_radius_m=self.goal_radius_m,
                    reference_commit=REFERENCE_COMMIT,
                    instantaneous_support_velocity_gate=False,
                    minimum_support_force_gate=False, precision_overlap_gate=False)


def pair_geometry(base, upper, spec):
    base, upper = matrix(base), matrix(upper)
    delta = upper[:3, 3] - base[:3, 3]
    xy = float(np.linalg.norm(delta[:2]))
    z_error = float(abs(delta[2] - spec.side_m))
    return dict(xy_m=xy, center_z_difference_m=float(delta[2]), z_error_m=z_error,
                on_lower=bool(xy <= spec.xy_limit_m + 1e-12
                              and z_error <= spec.z_tolerance_m + 1e-12))


def evaluate_stack(poses, *, free, no_arm_contact, goal_xy, table_z, spec):
    transforms = np.asarray(poses, dtype=float)
    free = np.asarray(free)
    goal = np.asarray(goal_xy, dtype=float)
    if (transforms.shape != (3, 4, 4) or free.shape != (3,) or free.dtype.kind != 'b'
            or type(no_arm_contact) is not bool or goal.shape != (2,)
            or not np.isfinite(np.r_[goal, table_z]).all()):
        raise ValueError('Invalid measured stack evidence')
    transforms = [matrix(t) for t in transforms]
    pairs = [pair_geometry(a, b, spec) for a, b in zip(transforms, transforms[1:])]
    distances = [float(np.linalg.norm(t[:2, 3] - goal)) for t in transforms]
    bottom_error = float(abs(transforms[0][2, 3] - table_z - spec.side_m / 2))
    in_region = all(d < spec.goal_radius_m for d in distances)
    on_table = bottom_error <= spec.z_tolerance_m + 1e-12
    released = bool(free.all() and no_arm_contact)
    return dict(success=bool(all(p['on_lower'] for p in pairs) and in_region
                             and on_table and released),
                pairs=pairs, goal_distances_m=distances, in_region=in_region,
                bottom_height_error_m=bottom_error, bottom_on_table=on_table,
                all_free=bool(free.all()), no_arm_contact=no_arm_contact)


class ReleaseObservation:
    """Brief real-time observation, using geometry/separation rather than speed."""
    def __init__(self, *, start_step, goal_xy, table_z, spec):
        if type(start_step) is not int or start_step < 0:
            raise ValueError('Invalid observation start step')
        self.start_step = start_step
        self.last_step = start_step
        self.valid_since = None
        self.goal_xy, self.table_z, self.spec = goal_xy, table_z, spec
        self.passed = False
        self.last_result = None

    def observe(self, step, dt, poses, *, free, no_arm_contact):
        if (type(step) is not int or not math.isfinite(dt) or abs(dt-.004) > 1e-9
                or step < self.last_step):
            raise ValueError('Invalid observation clock')
        contiguous = step in (self.last_step, self.last_step + 1)
        self.last_step = step
        result = evaluate_stack(poses, free=free, no_arm_contact=no_arm_contact,
                                goal_xy=self.goal_xy, table_z=self.table_z, spec=self.spec)
        self.last_result = result
        if not contiguous or not result['success']:
            self.valid_since = None
            self.passed = False
        if not result['success']:
            return False
        if self.valid_since is None:
            self.valid_since = step
        self.passed = bool((step-self.start_step)*dt >= self.spec.observation_s-1e-12
                           and (step-self.valid_since)*dt >= self.spec.valid_tail_s-1e-12)
        return self.passed
