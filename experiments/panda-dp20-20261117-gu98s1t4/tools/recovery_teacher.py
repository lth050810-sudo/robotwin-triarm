"""Explicit teacher intervention for data collection; never imported by policy."""
from panda_scripted_teacher import ScriptedTeacher


def make_recovery_teacher(script, observation):
    feedback = observation.get('previous_result') or {}
    contact = observation.get('contact') or {}
    states = contact.get('states') or {}
    if (feedback.get('accepted') is not False or feedback.get('executed_steps') != 0
            or feedback.get('safety_abort') is not False
            or type(observation.get('sim_step')) is not int
            or feedback.get('sim_step') != observation['sim_step']
            or any(states.get(f'arm_{i}') != 'FREE' for i in range(3))
            or contact.get('pending') is not None or contact.get('release_adjustment') is not None):
        raise ValueError('Recovery requires a real zero-step rejection in safe all-FREE state')
    first_close = next((i for i, row in enumerate(script) if row.get('label') == 'close_chunk_0'), None)
    candidates = [i for i, row in enumerate(script[:first_close])
                  if row.get('kind') == 'move' and row.get('action_type') == 'qpos'
                  and row.get('label', '').startswith('approach_2:')]
    if first_close is None or not candidates:
        raise ValueError('Validated reference has no pregrasp recovery candidate')
    start = candidates[-1]
    return ScriptedTeacher(script[start:]), start
