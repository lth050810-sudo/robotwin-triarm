import copy
import numpy as np

def test_free_motion_is_supervised_continuously_without_changing_decoded_action():
    from limit_pose_copy import relabel_record
    from policy.robofactory_dp_panda.codec import encode_payload,decode_payload
    payload=dict(kind='move',action_type='qpos',action=[.2]*24,holding=[])
    obs=dict(control_target=[.2]*24,contact=dict(gripper_targets={f'arm_{i}':.2 for i in range(3)},release_adjustment=None))
    label=encode_payload(payload,obs)
    record=dict(positive_label=True,label=label,observation=obs)
    original=copy.deepcopy(record)
    changed=relabel_record(record)
    assert not np.asarray(changed['label']['copy_pose']).any()
    for i in range(3):assert np.asarray(changed['label']['continuous_valid'])[8*i:8*i+7].all()
    assert decode_payload(changed['label'],obs)==payload
    assert np.array_equal(record['label']['copy_pose'],original['label']['copy_pose'])

def test_release_and_rejected_records_are_not_relabelled():
    from limit_pose_copy import relabel_record
    for positive,adjustment in [(False,None),(True,dict(arm='arm_0'))]:
        r=dict(positive_label=positive,observation=dict(contact=dict(release_adjustment=adjustment)),label=dict(kind=0,copy_pose=[True]*3,continuous_valid=[False]*48))
        assert relabel_record(r)==r

def test_ordinary_ee_mixed_pose_flags_keep_gripper_flags_and_targets():
    from limit_pose_copy import relabel_record
    from policy.robofactory_dp_panda.codec import encode_payload,decode_payload
    action=([0.,0.,1.,1.,0.,0.,0.,.3])*3
    action[8]=.1
    p=dict(kind='move',action_type='ee',action=action,holding=[])
    obs=dict(ee=[[0.,0.,1.,1.,0.,0.,0.]]*3,contact=dict(gripper_targets={f'arm_{i}':.3 for i in range(3)},release_adjustment=None))
    before=encode_payload(p,obs);after=relabel_record(dict(positive_label=True,label=before,observation=obs))['label']
    assert list(before['copy_pose'])==[True,False,True]
    np.testing.assert_array_equal(after['copy_grip'],before['copy_grip'])
    assert decode_payload(after,obs)==p
