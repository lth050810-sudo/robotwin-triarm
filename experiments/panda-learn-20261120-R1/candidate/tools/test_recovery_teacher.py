"""Takeover must never conceal a safety failure or an unfinished grasp."""
from copy import deepcopy
import pytest
from recovery_teacher import make_recovery_teacher


def public_failure():
    return dict(sim_step=42, contact=dict(states={f'arm_{i}': 'FREE' for i in range(3)}, pending=None,
                             release_adjustment=None, gripper_targets={f'arm_{i}': 1. for i in range(3)}),
                previous_result=dict(accepted=False, executed_steps=0, safety_abort=False, sim_step=42,
                                     reason=dict(code='request_rejected')))


def reference_candidates():
    return [dict(kind='move', action_type='qpos', action=[v] * 24, holding=[], label=label)
            for v, label in [(0., 'approach_0:1'), (.1, 'approach_2:2'), (.2, 'approach_2:3'), (.3, 'open_centering:4')]] + [
                dict(kind='contact', duration_steps=100, label='close_chunk_0',
                     requests=[dict(arm=f'arm_{i}', object=f'block_{i}', op='begin_close') for i in range(3)])]


def test_first_teacher_action_is_actual_pregrasp_correction():
    script = reference_candidates(); before = deepcopy(script)
    teacher, start = make_recovery_teacher(script, public_failure())
    request = teacher.choose(public_failure())
    assert start == 2
    assert request['action'] == [.2] * 24
    assert request['holding'] == []
    assert teacher.label == 'approach_2:3'
    assert script == before


@pytest.mark.parametrize('change', ['accepted', 'physics', 'safety', 'held', 'closing', 'pending', 'release', 'missing', 'stale_clock'])
def test_takeover_refuses_ineligible_actual_state(change):
    obs = public_failure()
    if change == 'accepted': obs['previous_result']['accepted'] = True
    if change == 'physics': obs['previous_result']['executed_steps'] = 1
    if change == 'safety': obs['previous_result']['safety_abort'] = True
    if change == 'held': obs['contact']['states']['arm_0'] = 'HELD'
    if change == 'closing': obs['contact']['states']['arm_2'] = 'CLOSING'
    if change == 'pending': obs['contact']['pending'] = dict(kind='close')
    if change == 'release': obs['contact']['release_adjustment'] = dict(arm='arm_0')
    if change == 'missing': obs['contact']['states'].pop('arm_1')
    if change == 'stale_clock': obs['previous_result']['sim_step'] = 41
    with pytest.raises(ValueError): make_recovery_teacher(reference_candidates(), obs)


def test_no_reference_pregrasp_candidate_cannot_be_fabricated():
    with pytest.raises(ValueError): make_recovery_teacher(reference_candidates()[-1:], public_failure())
