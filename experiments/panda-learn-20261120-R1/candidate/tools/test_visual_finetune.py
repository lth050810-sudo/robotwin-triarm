import torch
import fine_tune_visual as training


def test_encoder_monitor_skips_empty_placeholder_and_observes_update():
    from policy.robofactory_dp_panda.policy import PandaRequestPolicy,CAMERAS,LOW_DIM
    model=PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128))
    assert next(model.encoder.parameters()).numel()==0
    probe=training.encoder_probe_parameter(model)
    before=probe.detach().clone()
    obs={k:torch.rand(1,3,3,32,32) for k in CAMERAS};obs['low']=torch.zeros(1,3,LOW_DIM)
    optimizer=torch.optim.SGD(model.parameters(),lr=.01)
    model.features(obs).square().mean().backward()
    assert probe.grad is not None and torch.count_nonzero(probe.grad)>0
    optimizer.step()
    change=(probe.detach()-before).abs().max()
    assert torch.isfinite(change) and change>0
