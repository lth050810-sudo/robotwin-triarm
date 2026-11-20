from copy import deepcopy
import hashlib
import json
import pytest
from recovery_acceptance import origin_mask, require_recovery_evidence, assess_recovery


def records(tmp_path):
    rows=[]; ledger=[]
    for i,(origin,accepted) in enumerate([('model',True),('model',False),('teacher',True),('teacher',False)]):
        row=dict(index=i, returned_accepted=accepted, positive_label=accepted, observation_step=50 if i==0 else 51, end_step=51,
                 feedback=dict(accepted=accepted, executed_steps=int(accepted), safety_abort=False))
        rows.append(row); hashes={}
        for suffix in ('.json','-request.json','.npz'):
            name=f'decision-{i:06d}{suffix}'; data=json.dumps(row).encode()+suffix.encode()
            (tmp_path/name).write_bytes(data); hashes[name]=hashlib.sha256(data).hexdigest()
        ledger.append(dict(index=i,origin=origin,artifacts=hashes))
    return rows,ledger


def test_only_accepted_teacher_rows_receive_supervision(tmp_path):
    rows,ledger=records(tmp_path)
    assert origin_mask(rows,ledger,tmp_path,1)==[False,False,True,False]


@pytest.mark.parametrize('bad', ['origin','duplicate','hash','handoff'])
def test_unbound_or_fabricated_controller_origin_is_rejected(tmp_path,bad):
    rows,ledger=records(tmp_path)
    if bad=='origin':ledger[0]['origin']='teacher'
    if bad=='duplicate':ledger[2]['index']=1
    if bad=='hash':(tmp_path/'decision-000002.npz').write_bytes(b'changed')
    if bad=='handoff':rows[1]['returned_accepted']=True
    with pytest.raises(ValueError):origin_mask(rows,ledger,tmp_path,1)


def valid_report():
    return dict(error=None,learned_success=False,source_unchanged=True,physical=dict(passed=True),timing=dict(passed=True),
                validation=dict(passed=True),manifest=dict(completed=True,label_source='interface_probe',full_task_bc_candidate=False))


@pytest.mark.parametrize('bad',['incomplete','timing','physical','source','learned','full_teacher','validation','error'])
def test_incomplete_or_misreported_recovery_is_not_training_eligible(bad):
    r=valid_report()
    if bad=='incomplete':r['manifest']['completed']=False
    if bad in ('timing','physical','validation'):r[bad]['passed']=False
    if bad=='source':r['source_unchanged']=False
    if bad=='learned':r['learned_success']=True
    if bad=='full_teacher':r['manifest']['full_task_bc_candidate']=True
    if bad=='error':r['error']='execution failed'
    with pytest.raises(ValueError):require_recovery_evidence(r)


def test_complete_recovery_can_be_eligible_without_being_full_teacher():
    require_recovery_evidence(valid_report())


def test_unrecorded_physics_cannot_pass_even_with_terminal_success():
    r=assess_recovery([dict(step=12)],[],[],dict(physical_task_success=True,all_arms_home=True),dict(),10,12,2)
    assert r['passed'] is False
    assert 'physical' in ' '.join(r['failures']).lower()
