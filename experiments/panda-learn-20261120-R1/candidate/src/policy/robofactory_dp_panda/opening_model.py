import torch
from torch import nn


class OpeningTargets(nn.Module):
    """Per-arm Gaussian basis regression of absolute joint targets."""
    def __init__(self):
        super().__init__()
        for name,shape in [('center',(2304,)),('projection',(2304,19)),('features',(3,256,33)),('weights',(3,256,7))]:
            self.register_buffer(name,torch.zeros(shape,dtype=torch.float64))
        self.register_buffer('sizes',torch.zeros(3,dtype=torch.long))

    def features_for(self,descriptor,history):
        # history is the original three-frame public low-dimensional observation.
        q=history[...,24:48].reshape(-1,3,3,8)[...,:7].double()
        current=q[:,-1]
        image=(descriptor.double()-self.center)@self.projection
        return torch.cat([image[:,None].expand(-1,3,-1),current/.045,(q[:,-2]-current)/.18],dim=-1)

    def forward(self,descriptor,history,prior):
        x=self.features_for(descriptor,history)
        out=prior.clone()
        for a in range(3):
            n=int(self.sizes[a])
            if not n: continue
            distance=(x[:,a,None]-self.features[a,:n]).square().sum(-1)
            values=(-distance).softmax(-1)@self.weights[a,:n]
            out[:,a]=torch.where((distance.min(-1).values<=9)[:,None],values.to(out),out[:,a])
        return out
