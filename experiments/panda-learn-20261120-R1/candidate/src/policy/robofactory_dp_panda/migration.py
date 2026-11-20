"""Training-only input migration; orientation columns must be learned anew."""
import torch
from .policy import PandaRequestPolicy


def rotation_low_mapping(include_time):
    pairs=[(i,i) for i in range(48)]
    pairs.extend((48+7*arm+k,48+9*arm+k) for arm in range(3) for k in range(3))
    pairs.extend((i,i+6) for i in range(69,103+int(include_time)))
    return pairs


def convert_rotation6d(model):
    if model.config.get('rotation_representation','quaternion')=='matrix6d':return model
    # All new columns are zeroed and all other parameters copied. Discarded
    # constructor initializers must not advance the later training noise stream.
    with torch.random.fork_rng(devices=[]):
        new=PandaRequestPolicy(**dict(model.config,rotation_representation='matrix6d')).to(next(model.parameters()).device)
    state={k:v for k,v in model.state_dict().items() if k not in ('context.0.weight','low_center','low_scale')}
    loaded=new.load_state_dict(state,strict=False)
    if set(loaded.missing_keys)!={'context.0.weight','low_center','low_scale'} or loaded.unexpected_keys:raise ValueError('Unexpected rotation migration keys')
    old_width=2048+model.low_center.numel();new_width=2048+new.low_center.numel()
    pairs=rotation_low_mapping(model.config['include_time'])
    with torch.no_grad():
        dest=new.context[0].weight.reshape(256,3,new_width)
        src=model.context[0].weight.reshape(256,3,old_width)
        dest.zero_();dest[:,:,:2048].copy_(src[:,:,:2048])
        for old,current in pairs:
            dest[:,:,2048+current].copy_(src[:,:,2048+old])
            new.low_center[current].copy_(model.low_center[old]);new.low_scale[current].copy_(model.low_scale[old])
    return new.train(model.training)
