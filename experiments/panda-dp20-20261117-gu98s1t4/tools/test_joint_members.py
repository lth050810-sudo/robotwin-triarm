import torch
from policy.robofactory_dp_panda.policy import PandaRequestPolicy

def test_joint_member_decoding_forbids_empty_contact_but_allows_empty_move():
    model=PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128),membership_mode='categorical')
    scores=torch.tensor([10.,2.,1.,3.,1.,1.,1.,4.])
    assert model.decode_members(scores,0).tolist()==[False,False,False]
    assert model.decode_members(scores,2).tolist()==[True,True,True]

def test_binary_to_joint_conversion_preserves_other_heads_and_member_distribution():
    from fine_tune_cached import convert_joint_members
    old=PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128)).eval()
    x=torch.randn(2,256);before=old.heads(x);new=convert_joint_members(old);after=new.heads(x)
    for i in [0,2,3,4,5]:torch.testing.assert_close(before[i],after[i])
    probabilities=before[1].sigmoid()
    expected=[]
    for mask in range(8):
        bits=torch.tensor([bool(mask&(1<<i)) for i in range(3)])
        expected.append(torch.where(bits,probabilities,1-probabilities).prod(-1))
    torch.testing.assert_close(after[1].softmax(-1),torch.stack(expected,-1))

def test_joint_member_checkpoint_configuration_survives(tmp_path):
    from policy.robofactory_dp_panda.train import save_checkpoint,load_checkpoint
    m=PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128),membership_mode='categorical')
    p=tmp_path/'joint.pt';save_checkpoint(p,m,{})
    restored,_=load_checkpoint(p,'cpu')
    assert restored.config['membership_mode']=='categorical'
    context=torch.randn(2,256)
    for a,b in zip(m.heads(context),restored.heads(context)):torch.testing.assert_close(a,b)


def test_legacy_checkpoint_without_membership_configuration_loads_binary(tmp_path):
    from policy.robofactory_dp_panda.train import save_checkpoint,load_checkpoint
    model=PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128))
    p=tmp_path/'legacy.pt';save_checkpoint(p,model,{})
    data=torch.load(p,weights_only=False);del data['config']['membership_mode'];torch.save(data,p)
    restored,_=load_checkpoint(p,'cpu')
    assert restored.config['membership_mode']=='binary'
    for key,value in model.state_dict().items():torch.testing.assert_close(value,restored.state_dict()[key])


def test_joint_member_loss_encodes_sets_and_masks_rejected_events():
    import types
    from torch.nn import functional as F
    model=PandaRequestPolicy(image_shape=(3,32,32),widths=(32,64,128),membership_mode='categorical')
    model.features=types.MethodType(lambda self,obs:obs['context'],model)
    context=torch.randn(1,256)
    valid=torch.tensor([[True,False,True,False,False,False,False,False]])
    members=torch.zeros(1,8,3);members[0,0]=torch.tensor([1.,0.,1.]);members[0,2]=1
    batch=dict(obs={'context':context},continuous=torch.zeros(1,8,48),continuous_valid=torch.zeros(1,8,48,dtype=torch.bool),valid=valid,kind=torch.zeros(1,8,dtype=torch.long),members=members,support=torch.zeros(1,8,3),duration=torch.ones(1,8,dtype=torch.long))
    heads=model.heads(context)
    expected=F.cross_entropy(heads[1][0,[0,2]],torch.tensor([5,7]))+F.binary_cross_entropy_with_logits(heads[2][0,[0,2]],torch.zeros(2,3))
    actual=model.compute_loss(batch)['membership']
    torch.testing.assert_close(actual,expected)
    actual.backward()
    gradient=model.discrete.bias.grad.reshape(8,325)[:,8:16]
    assert torch.count_nonzero(gradient[[0,2]])>0
    assert torch.count_nonzero(gradient[[1,3,4,5,6,7]])==0
    changed=dict(batch,members=members.clone());changed['members'][0,1]=1
    torch.testing.assert_close(model.compute_loss(changed)['membership'],actual.detach())
