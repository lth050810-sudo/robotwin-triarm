import pytest
from policy.robofactory_dp_panda.codec import encode_payload,decode_payload

def observed(states=None):
    return dict(contact=dict(states=states or {'arm_0':'FREE','arm_1':'HELD','arm_2':'RELEASED'},pending=None))

def test_opt_in_move_only_echoes_public_holding_without_changing_motion():
    payload=dict(kind='move',action_type='qpos',action=[.3]*24,holding=[])
    prediction=encode_payload(payload)
    out=decode_payload(prediction,observed(),observed_holding=True)
    assert out['action']==payload['action']
    assert out['holding']==[dict(arm='arm_1',object='block_1')]
    assert decode_payload(prediction,observed())==payload

def test_contact_choice_is_never_filled_from_public_holding():
    payload=dict(kind='contact',duration_steps=100,requests=[dict(arm='arm_0',object='block_0',op='begin_close')])
    assert decode_payload(encode_payload(payload),observed(),observed_holding=True)==payload

def test_public_state_mode_rejects_unheld_support_and_unfinished_contact():
    p=encode_payload(dict(kind='move',action_type='qpos',action=[.3]*24,holding=[]))
    p['support'][0]=True
    with pytest.raises(ValueError):decode_payload(p,observed(),observed_holding=True)
    p['support'][0]=False
    obs=observed();obs['contact']['pending']={'kind':'close'}
    with pytest.raises(ValueError):decode_payload(p,obs,observed_holding=True)
    with pytest.raises(ValueError):decode_payload(p,observed({'arm_0':'LOST','arm_1':'HELD','arm_2':'FREE'}),observed_holding=True)

def test_opt_in_removes_false_holding_claim_but_keeps_model_support_on_held_arm():
    p=encode_payload(dict(kind='move',action_type='qpos',action=[.3]*24,holding=[dict(arm='arm_2',object='block_2')]))
    free=observed({f'arm_{i}':'FREE' for i in range(3)})
    out=decode_payload(p,free,observed_holding=True)
    assert out['holding']==[] and out['action']==[.3]*24
    p['support'][1]=True
    out=decode_payload(p,observed(),observed_holding=True)
    assert out['holding']==[dict(arm='arm_1',object='block_1',support='block_0')]
