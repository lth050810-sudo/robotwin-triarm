import torch

def test_sample_parameterization_uses_clean_target_and_roundtrips(tmp_path):
    from policy.robofactory_dp_panda.policy import PandaRequestPolicy,CAMERAS,LOW_DIM
    from policy.robofactory_dp_panda.train import save_checkpoint,load_checkpoint
    model=PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128),prediction_type='sample')
    assert model.scheduler.config.prediction_type=='sample'
    obs={k:torch.zeros(1,3,3,32,32) for k in CAMERAS};obs['low']=torch.zeros(1,3,LOW_DIM)
    batch=dict(obs=obs,continuous=torch.full((1,8,48),.25),continuous_valid=torch.ones(1,8,48,dtype=torch.bool),valid=torch.ones(1,8,dtype=torch.bool),kind=torch.zeros(1,8,dtype=torch.long),members=torch.zeros(1,8,3),support=torch.zeros(1,8,3),duration=torch.ones(1,8,dtype=torch.long))
    handle=model.unet.register_forward_hook(lambda module,args,output:torch.full_like(output,.25))
    loss=model.compute_loss(batch)['diffusion']
    handle.remove()
    assert loss.item()==0, 'Sample prediction must supervise clean normalized actions'
    path=tmp_path/'sample.pt';save_checkpoint(path,model,{'step':0})
    restored,_=load_checkpoint(path,'cpu')
    assert restored.scheduler.config.prediction_type=='sample'

def test_unknown_prediction_parameterization_rejected():
    import pytest
    from policy.robofactory_dp_panda.policy import PandaRequestPolicy
    with pytest.raises(ValueError):PandaRequestPolicy(prediction_type='unknown')
