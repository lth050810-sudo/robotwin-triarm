"""Regress seven joint increments per moving arm in free-hand qpos moves."""
import torch
from torch import nn
from torch.nn import functional as F
from .observation import STATES


class FreeQposHead(nn.Module):
    def __init__(self, low_dim):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(256+low_dim,256),nn.SiLU(),
                                    nn.Linear(256,256),nn.SiLU(),nn.Linear(256,21))

    def forward(self,context,normalized_low):
        features=torch.cat((F.layer_norm(context,(256,)),normalized_low),dim=-1)
        return self.layers(features).reshape(-1,3,7)


def eligible(low, rotation):
    # Layout from encode_observation: state, control target, three EE poses,
    # goal XY, then one-hot contact states per arm, gripper targets and pending.
    first=24+24+3*(9 if rotation=='matrix6d' else 7)+2
    states=low[...,first:first+3*len(STATES)].reshape(*low.shape[:-1],3,len(STATES))
    return (states[...,STATES.index('FREE')]==1).all(-1) & (low[...,first+3*len(STATES)+3]==0)


def reference_joints(low):
    return low[...,24:48].reshape(*low.shape[:-1],3,8)[...,:7]
