import copy
import io
import json
import hashlib
import numpy as np
import pytest
import torch


def observation():
    from policy.robofactory_dp_panda.observation import CAMERAS
    return dict(images={k:np.zeros((240,320,3),dtype=np.uint8) for k in CAMERAS},
        state=np.arange(24)/10,control_target=np.arange(24)/9,
        ee=np.array([[1,2,3,1,0,0,0],[4,5,6,0,1,0,0],[7,8,9,0,0,1,0]],float),
        goal_xy_m=[0,-.08],contact=dict(states={f'arm_{i}':'FREE' for i in range(3)},
        gripper_targets={f'arm_{i}':1 for i in range(3)},pending=None),
        previous_result=dict(accepted=True,executed_steps=50),sim_time=12.)


def test_rotation6d_sign_scale_invariance_and_known_axis():
    from policy.robofactory_dp_panda.observation import quaternion_to_rotation6d
    q=np.array([np.sqrt(.5),0,0,np.sqrt(.5)])
    expected=[0,1,0,-1,0,0]
    for value in (q,-q,7*q):
        np.testing.assert_allclose(quaternion_to_rotation6d(value),expected,atol=1e-14)
    np.testing.assert_array_equal(quaternion_to_rotation6d(q),quaternion_to_rotation6d(-q))


def test_rotation6d_is_continuous_across_pi_and_preserves_raw_observation():
    from policy.robofactory_dp_panda.observation import encode_observation
    a=observation();b=copy.deepcopy(a);eps=1e-5
    a['ee'][1,3:]=[np.cos((np.pi-eps)/2),0,0,np.sin((np.pi-eps)/2)]
    b['ee'][1,3:]=[-np.cos((np.pi+eps)/2),0,0,-np.sin((np.pi+eps)/2)]
    before=a['ee'].copy()
    x=encode_observation(a,include_time=True,rotation_representation='matrix6d')
    y=encode_observation(b,include_time=True,rotation_representation='matrix6d')
    assert x['low'].shape==(110,)
    assert np.max(np.abs(x['low']-y['low']))<3*eps
    np.testing.assert_array_equal(a['ee'],before)
    b=copy.deepcopy(a);b['ee'][:,3:]*=-1
    np.testing.assert_array_equal(x['low'],encode_observation(b,include_time=True,rotation_representation='matrix6d')['low'])


@pytest.mark.parametrize('q',[[0,0,0,0],[np.nan,0,0,1],[np.inf,0,0,1],[1,0,0]])
def test_rotation6d_rejects_invalid_rotations(q):
    from policy.robofactory_dp_panda.observation import quaternion_to_rotation6d
    with pytest.raises(ValueError):quaternion_to_rotation6d(q)


def test_legacy_encoding_is_explicitly_preserved():
    from policy.robofactory_dp_panda.observation import encode_observation,low_dimension
    a=observation();default=encode_observation(a,include_time=True)
    explicit=encode_observation(a,include_time=True,rotation_representation='quaternion')
    np.testing.assert_array_equal(default['low'],explicit['low'])
    np.testing.assert_array_equal(default['low'][:69],np.concatenate([a['state'],a['control_target'],a['ee'].ravel()]).astype(np.float32))
    assert low_dimension('quaternion')==103 and low_dimension('matrix6d')==109
    with pytest.raises(ValueError):low_dimension('unknown')


def test_rotation6d_offline_and_online_projection_are_identical(tmp_path,monkeypatch):
    from policy.robofactory_dp_panda import transport
    from policy.robofactory_dp_panda.train import cache_observations
    from policy.robofactory_dp_panda.observation import CAMERAS
    raw=observation();path=tmp_path/'obs.npz'
    np.savez(path,**raw['images'],state=raw['state'],control_target=raw['control_target'],ee=raw['ee'])
    meta={k:v for k,v in raw.items() if k not in ('images','state','control_target','ee')}
    row=dict(observation_file=str(path),observation_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),observation=meta)
    class Dataset:episodes=[dict(records=[row])]
    offline=cache_observations(Dataset(),include_time=True,rotation_representation='matrix6d')[str(path)]
    packets=[]
    class Socket:
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def settimeout(self,*a):pass
        def connect(self,*a):pass
    monkeypatch.setattr(transport.socket,'socket',lambda *a:Socket())
    monkeypatch.setattr(transport,'send_frame',lambda sock,data:packets.append(data))
    monkeypatch.setattr(transport,'receive_frame',lambda sock:json.dumps(dict(transaction_id=json.loads(packets[0])['transaction_id'],prediction={'test':True})).encode())
    client=transport.PolicyClient('unused',include_time=True,rotation_representation='matrix6d')
    assert client.predict(raw)=={'test':True}
    assert json.loads(packets[0])['rotation_representation']=='matrix6d'
    with np.load(io.BytesIO(packets[1])) as f:
        for key in (*CAMERAS,'low'):
            for i in range(3):np.testing.assert_array_equal(f[key][i],offline[key])


def test_rotation_migration_preserves_shared_weights_and_maps_all_public_fields(tmp_path):
    from policy.robofactory_dp_panda.policy import PandaRequestPolicy
    from policy.robofactory_dp_panda.migration import convert_rotation6d,rotation_low_mapping
    from policy.robofactory_dp_panda.train import save_checkpoint,load_checkpoint
    from fine_tune_cached import use_state_only_context
    old=PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128),include_time=True)
    with torch.no_grad():
        old.low_center.copy_(torch.arange(104));old.low_scale.copy_(torch.arange(104)+1)
    rng=torch.get_rng_state().clone()
    new=convert_rotation6d(old)
    torch.testing.assert_close(torch.get_rng_state(),rng,atol=0,rtol=0)
    assert new.config['rotation_representation']=='matrix6d' and new.low_center.numel()==110
    mapping=rotation_low_mapping(True)
    assert (0,0) in mapping and (48,48) in mapping and (55,57) in mapping and (62,66) in mapping
    assert (69,75) in mapping and (103,109) in mapping and len(mapping)==92
    for before,after in mapping:
        assert new.low_center[after]==old.low_center[before]
        assert new.low_scale[after]==old.low_scale[before]
        for t in range(3):
            torch.testing.assert_close(new.context[0].weight[:,t*2158+2048+after],old.context[0].weight[:,t*2152+2048+before])
    for arm in range(3):
        for t in range(3):assert torch.count_nonzero(new.context[0].weight[:,t*2158+2048+48+9*arm+3:t*2158+2048+48+9*arm+9])==0
    for section in ('encoder','unet','discrete'):
        for key,value in getattr(old,section).state_dict().items():torch.testing.assert_close(getattr(new,section).state_dict()[key],value,atol=0,rtol=0)
    use_state_only_context(new)
    assert torch.count_nonzero(new.context[0].weight.reshape(256,3,-1)[:,:,:2048])==0
    path=tmp_path/'converted.pt';save_checkpoint(path,new,{'requires_retraining':True})
    loaded,_=load_checkpoint(path,'cpu');assert loaded.config==new.config
    assert convert_rotation6d(loaded) is loaded
