"""Features of the previous_result visible in the observation at decision t-3."""
import numpy as np


def feedback_vector(observation):
    result = observation.get('previous_result')
    if not result:
        return np.asarray([1.,0.,0.,0.,0.], dtype=np.float32)
    reason = result.get('reason')
    gap = reason.get('gap_m', 0.) if isinstance(reason, dict) else 0.
    values = np.asarray([0., result.get('accepted') is True,
                         result.get('safety_abort') is True,
                         np.log1p(result.get('executed_steps') or 0) / 6.,
                         1000. * gap], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Invalid previous-result feedback')
    return values
