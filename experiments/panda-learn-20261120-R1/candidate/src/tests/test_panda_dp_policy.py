import importlib
import pytest
import torch

def test_masked_events_contribute_no_loss_or_gradients():
    try:module=importlib.import_module('policy.robofactory_dp_panda.policy')
    except ModuleNotFoundError:pytest.fail('Mixed diffusion policy not implemented')
    model=module.PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128))
    batch=dict(obs={k:torch.zeros(1,3,3,32,32) for k in module.CAMERAS},continuous=torch.zeros(1,8,48),continuous_valid=torch.zeros(1,8,48,dtype=torch.bool),valid=torch.zeros(1,8,dtype=torch.bool),kind=torch.zeros(1,8,dtype=torch.long),members=torch.zeros(1,8,3),support=torch.zeros(1,8,3),duration=torch.zeros(1,8,dtype=torch.long))
    batch['obs']['low']=torch.zeros(1,3,module.LOW_DIM)
    losses=model.compute_loss(batch)
    assert losses['total'].item()==0
    losses['total'].backward()
    assert all(p.grad is None or torch.count_nonzero(p.grad)==0 for p in model.parameters())

def test_observation_encoder_does_not_read_audit_fields():
    try:module=importlib.import_module('policy.robofactory_dp_panda.observation')
    except ModuleNotFoundError:pytest.fail('Observation encoder not implemented')
    import numpy as np
    obs=dict(images={k:np.zeros((240,320,3),dtype=np.uint8) for k in module.CAMERAS},state=[0.]*24,control_target=[1.]*24,ee=[[0.]*7]*3,goal_xy_m=[0.,-.08],contact=dict(states={f'arm_{i}':'FREE' for i in range(3)},gripper_targets={f'arm_{i}':1. for i in range(3)},pending=None,release_adjustment=None),previous_result=None)
    base=module.encode_observation(obs)
    obs.update(seed=11003,task_stages=['secret'],reference_trajectory=[42])
    actual=module.encode_observation(obs)
    for k in base:np.testing.assert_array_equal(base[k],actual[k])

def test_checkpoint_preserves_normalizer_and_model_config(tmp_path):
    try:module=importlib.import_module('policy.robofactory_dp_panda.train')
    except ModuleNotFoundError:pytest.fail('Checkpoint training module not implemented')
    from policy.robofactory_dp_panda.policy import PandaRequestPolicy
    model=PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128))
    model.action_center.fill_(0.123)
    path=tmp_path/'model.pt'
    module.save_checkpoint(path,model,dict(step=1,manifest_sha256='test'))
    restored,meta=module.load_checkpoint(path,'cpu')
    assert restored.config==model.config
    assert torch.equal(restored.action_center,model.action_center)
    assert meta['step']==1

def test_loss_validity_does_not_leak_into_diffusion_condition():
    from policy.robofactory_dp_panda.policy import PandaRequestPolicy,CAMERAS,LOW_DIM
    model=PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128)).eval()
    obs={k:torch.zeros(1,3,3,32,32) for k in CAMERAS};obs['low']=torch.zeros(1,3,LOW_DIM)
    batch=dict(obs=obs,continuous=torch.zeros(1,8,48),continuous_valid=torch.ones(1,8,48,dtype=torch.bool),valid=torch.ones(1,8,dtype=torch.bool),kind=torch.zeros(1,8,dtype=torch.long),members=torch.zeros(1,8,3),support=torch.zeros(1,8,3),duration=torch.zeros(1,8,dtype=torch.long))
    seen=[]
    handle=model.unet.register_forward_pre_hook(lambda module,args,kwargs:seen.append((args[0].detach().clone(),kwargs['global_cond'].detach().clone())),with_kwargs=True)
    torch.manual_seed(7);model.compute_loss(batch)
    batch['valid'][:,:2]=False
    torch.manual_seed(7);model.compute_loss(batch)
    handle.remove()
    assert torch.equal(seen[0][1],seen[1][1]),'Future/padding validity leaked into type condition'
    assert torch.equal(seen[0][0],seen[1][0]),'Validity leaked into diffusion noise input'
