import importlib
import numpy as np
import torch

def module():return importlib.import_module('fine_tune_cached')

def test_uniform_sampling_keeps_every_positive_and_excludes_refusals():
    records=[dict(positive_label=p,label=dict(kind=k)) for p,k in [(True,0),(True,0),(True,6),(False,0)]]
    class D:pass
    d=D();d.index=[(dict(records=records),i) for i in range(4)]
    weights=module().sampling_weights(d,'uniform')
    np.testing.assert_allclose(weights,[1/3,1/3,1/3,0])
    balanced=module().sampling_weights(d,'balanced')
    np.testing.assert_allclose(balanced,[.25,.25,.5,0])


def test_no_op_downweight_preserves_contact_actions_and_excludes_refusals():
    rows=[]
    for kind,pose,grip,positive in [(0,[True]*3,[True]*3,True),(0,[False,True,True],[True]*3,True),(4,[True]*3,[True]*3,True),(0,[False]*3,[True]*3,False),(1,[True]*3,[False,True,True],True),(1,[True]*3,[True]*3,True)]:
        rows.append(dict(positive_label=positive,label=dict(kind=kind,copy_pose=pose,copy_grip=grip)))
    class D:pass
    d=D();d.index=[(dict(records=rows),i) for i in range(len(rows))]
    weights=module().sampling_weights(d,'no_op_downweight')
    np.testing.assert_allclose(weights,np.array([.1,1.,1.,0.,1.,.1])/3.2)

def test_cached_encoder_path_preserves_features_and_leaves_encoder_frozen():
    from policy.robofactory_dp_panda.policy import PandaRequestPolicy,CAMERAS,LOW_DIM
    model=PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128)).eval()
    obs={k:torch.rand(2,3,3,32,32) for k in CAMERAS};obs['low']=torch.rand(2,3,LOW_DIM)
    model.low_center.fill_(.2);model.low_scale.fill_(.7)
    expected=model.features(obs).detach()
    embedding=module().encode_history(model,obs)
    module().use_cached_encoder(model)
    actual=model.features({'embedding':embedding})
    torch.testing.assert_close(actual,expected)
    actual.sum().backward()
    assert all(p.grad is None and not p.requires_grad for p in model.encoder.parameters())
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.context.parameters())


def test_continuous_only_update_preserves_decision_heads():
    from policy.robofactory_dp_panda.policy import PandaRequestPolicy
    model=PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128),prediction_type='sample')
    module().use_cached_encoder(model);module().train_continuous_head_only(model)
    embedding=torch.randn(2,model.context[0].in_features)
    before=[v.detach().clone() for v in model.heads(model.features({'embedding':embedding}))]
    weights={k:v.detach().clone() for k,v in model.unet.state_dict().items()}
    batch=dict(obs={'embedding':embedding},continuous=torch.ones(2,8,48)*.1,continuous_valid=torch.ones(2,8,48,dtype=torch.bool),valid=torch.ones(2,8,dtype=torch.bool),kind=torch.zeros(2,8,dtype=torch.long),members=torch.zeros(2,8,3),support=torch.zeros(2,8,3),duration=torch.ones(2,8,dtype=torch.long))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-3)
    model.compute_loss(batch)['total'].backward();optimizer.step()
    after=model.heads(model.features({'embedding':embedding}))
    for a,b in zip(before,after):torch.testing.assert_close(a,b,atol=0,rtol=0)
    assert all(p.grad is None for layer in (model.encoder,model.context,model.discrete) for p in layer.parameters())
    assert any(not torch.equal(v,weights[k]) for k,v in model.unet.state_dict().items())

def test_time_gain_changes_only_public_clock_normalization_and_survives_save(tmp_path):
    from policy.robofactory_dp_panda.policy import PandaRequestPolicy
    from policy.robofactory_dp_panda.train import save_checkpoint,load_checkpoint
    model=PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128),include_time=True)
    before=model.low_scale.clone()
    module().set_time_gain(model,100.)
    torch.testing.assert_close(model.low_scale[:-1],before[:-1])
    assert model.low_scale[-1].item()==torch.tensor(.01).item()
    path=tmp_path/'gained.pt';save_checkpoint(path,model,{})
    loaded,_=load_checkpoint(path,'cpu')
    torch.testing.assert_close(loaded.low_scale,model.low_scale)

def test_cached_context_update_loads_into_ordinary_inference(tmp_path):
    from policy.robofactory_dp_panda.policy import PandaRequestPolicy,CAMERAS,LOW_DIM
    from policy.robofactory_dp_panda.train import save_checkpoint,load_checkpoint
    model=PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128),include_time=True).eval()
    obs={k:torch.rand(1,3,3,32,32) for k in CAMERAS};obs['low']=torch.rand(1,3,LOW_DIM+1)
    embedding=module().encode_history(model,obs);module().use_cached_encoder(model)
    optimizer=torch.optim.SGD(model.context.parameters(),lr=.01)
    model.features({'embedding':embedding}).square().mean().backward();optimizer.step()
    expected=model.features({'embedding':embedding}).detach()
    path=tmp_path/'updated.pt';save_checkpoint(path,model,{})
    loaded,_=load_checkpoint(path,'cpu')
    torch.testing.assert_close(loaded.features(obs),expected)

def test_state_only_ablation_ignores_images_after_update_and_checkpoint(tmp_path):
    from policy.robofactory_dp_panda.policy import PandaRequestPolicy,CAMERAS,LOW_DIM
    from policy.robofactory_dp_panda.train import save_checkpoint,load_checkpoint
    model=PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128),include_time=True).eval()
    module().use_state_only_context(model)
    a={k:torch.rand(1,3,3,32,32) for k in CAMERAS};a['low']=torch.rand(1,3,LOW_DIM+1)
    b={k:torch.rand_like(a[k]) for k in CAMERAS};b['low']=a['low'].clone()
    optimizer=torch.optim.SGD(model.context.parameters(),lr=.01)
    model.features(a).square().mean().backward();optimizer.step()
    torch.testing.assert_close(model.features(a),model.features(b),atol=0,rtol=0)
    p=tmp_path/'state-only.pt';save_checkpoint(p,model,{'state_only':True});loaded,_=load_checkpoint(p,'cpu')
    torch.testing.assert_close(loaded.features(a),loaded.features(b),atol=0,rtol=0)
