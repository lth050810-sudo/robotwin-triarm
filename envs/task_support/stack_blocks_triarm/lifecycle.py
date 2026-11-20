"""Automatic release observation driven solely by current physical evidence."""
from .factory_criteria import FactorySpec, ReleaseObservation


class TaskReleaseObservation:
    def __init__(self, *, goal_xy, table_z, spec=None):
        self.goal_xy, self.table_z = goal_xy, table_z
        self.spec = spec or FactorySpec()
        self.reset()

    def reset(self):
        self.monitor = None
        self.last_step = None

    def observe(self, step, dt, poses, *, free, no_arm_contact, fault):
        # Recontact/held state starts a new release interval. Missing physical
        # samples cannot count as an observed interval either.
        if self.last_step is not None and step not in (self.last_step, self.last_step + 1):
            self.monitor = None
        self.last_step = step
        if fault or not all(free) or not no_arm_contact:
            self.monitor = None
            return False
        if self.monitor is None:
            self.monitor = ReleaseObservation(start_step=step, goal_xy=self.goal_xy,
                                               table_z=self.table_z, spec=self.spec)
        return self.monitor.observe(step, dt, poses, free=free, no_arm_contact=no_arm_contact)
