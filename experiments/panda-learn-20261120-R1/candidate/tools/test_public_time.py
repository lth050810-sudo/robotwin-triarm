import numpy as np

def test_time_feature_distinguishes_public_wait_observations():
    from policy.robofactory_dp_panda.observation import encode_observation,CAMERAS,LOW_DIM
    obs=dict(images={k:np.zeros((240,320,3),dtype=np.uint8) for k in CAMERAS},state=[0.]*24,control_target=[1.]*24,ee=[[0.]*7]*3,goal_xy_m=[0.,-.08],contact=dict(states={f'arm_{i}':'FREE' for i in range(3)},gripper_targets={f'arm_{i}':1. for i in range(3)},pending=None),previous_result=None,sim_time=11.6)
    a=encode_observation(obs,include_time=True)
    obs['sim_time']=12.
    b=encode_observation(obs,include_time=True)
    np.testing.assert_array_equal(a['low'][:-1],b['low'][:-1])
    assert a['low'].shape==(LOW_DIM+1,)
    assert a['low'][-1]!=b['low'][-1]
    assert encode_observation(obs)['low'].shape==(LOW_DIM,)

def test_clock_checkpoint_records_input_dimension(tmp_path):
    from policy.robofactory_dp_panda.policy import PandaRequestPolicy
    from policy.robofactory_dp_panda.train import save_checkpoint,load_checkpoint
    model=PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128),include_time=True)
    p=tmp_path/'clock.pt';save_checkpoint(p,model,{})
    restored,_=load_checkpoint(p,'cpu')
    assert restored.config['include_time'] is True
    assert restored.low_center.numel()==104
