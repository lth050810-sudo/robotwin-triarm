import copy
import importlib
import json
from pathlib import Path
import numpy as np
import pytest

def codec():
    try:
        return importlib.import_module('policy.robofactory_dp_panda.codec')
    except ModuleNotFoundError:
        pytest.fail('The approved request codec is not implemented')

def test_contact_roundtrip_preserves_explicit_support_and_duration():
    p = dict(kind='contact', duration_steps=100, requests=[dict(arm='arm_2', object='block_2', op='begin_release', support='block_1')])
    c = codec()
    assert c.decode_payload(c.encode_payload(p), {}) == p

def test_move_roundtrip_preserves_all_three_arms_and_holding():
    p = dict(kind='move', action_type='qpos', action=[float(i)/10 for i in range(24)], holding=[dict(arm='arm_1',object='block_1',support='block_0')])
    c = codec()
    assert c.decode_payload(c.encode_payload(p), {}) == p

@pytest.mark.parametrize('update', [dict(sequence=0),dict(duration_steps=301),dict(requests=[]),dict(duration_steps=True)])
def test_invalid_requests_are_rejected(update):
    p = dict(kind='contact', duration_steps=100, requests=[dict(arm='arm_0',object='block_0',op='begin_close')])
    p.update(update)
    with pytest.raises(ValueError):
        codec().encode_payload(p)

def test_zero_quaternion_is_rejected():
    with pytest.raises(ValueError):
        codec().encode_payload(dict(kind='move',action_type='ee',action=[0.]*24,holding=[]))

def test_unit_quaternion_is_not_normalized_a_second_time():
    q=[0.00010770419427612775,-0.7065859677519315,-9.360889851162124e-05,0.7076271969146232]
    p=dict(kind='move',action_type='ee',action=([0.,0.,1.]+q+[1.])*3,holding=[])
    c=codec()
    assert c.decode_payload(c.encode_payload(p),{})['action']==p['action']

def test_current_value_reuse_is_selected_by_model_not_automatic():
    c=codec();p=dict(kind='move',action_type='qpos',action=[0.]*24,holding=[])
    encoded=c.encode_payload(p)
    encoded['copy_pose']=np.array([True,False,False]);encoded['copy_grip']=np.array([True,False,False])
    obs=dict(control_target=list(np.arange(24,dtype=float)),contact=dict(gripper_targets={'arm_0':.5776,'arm_1':.6,'arm_2':.7}))
    actual=c.decode_payload(encoded,obs)['action']
    assert actual[:7]==list(np.arange(7,dtype=float))
    assert actual[7]==.5776
    assert actual[8:]==[0.]*16
    encoded['copy_pose'][:]=False;encoded['copy_grip'][:]=False
    assert c.decode_payload(encoded,obs)['action']==[0.]*24

def test_all_real_positive_labels_roundtrip():
    root=Path('/mnt/yy2607004_hs/robotwin-triarm/panda-teacher-20261116-ekwkkru_-data-v3')
    if not root.exists(): pytest.skip('Server data required')
    c=codec(); count=0
    for path in sorted(root.glob('*/decisions/decision-*.json')):
        if path.name.endswith('-request.json'): continue
        row=json.loads(path.read_text())
        if not row['positive_label']: continue
        p=row['payload']; q=c.decode_payload(c.encode_payload(p),{})
        if p['kind']=='move':
            np.testing.assert_allclose(q.pop('action'),p['action'],atol=1e-7,rtol=1e-7)
            p={k:v for k,v in p.items() if k!='action'}
        assert q==p, str(path)
        count+=1
    assert count==461
