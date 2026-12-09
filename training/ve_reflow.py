"""Conditional Reflow student for a broad VE Gaussian prior."""
import torch
from torch import nn
from .conditional import ConditionalField,ConditionDomain

class VEReflowVelocity(nn.Module):
    def __init__(self,domain,architecture,prior_std):
        super().__init__();self.domain=domain;self.architecture=architecture;self.prior_std=prior_std
        self.field=ConditionalField('linear',domain,**architecture)
    def normalized_velocity(self,x,t,c):return self.field.raw(x/self.prior_std,t,c)
    def forward(self,x,t,c):return self.prior_std*self.normalized_velocity(x,t,c)


def load_ve_reflow(path,device='cpu'):
    ck=torch.load(path,map_location=device,weights_only=True)
    if ck.get('model_type')!='conditional_ve_reflow' or ck.get('format_version')!=1:raise ValueError('Expected VE Reflow checkpoint')
    model=VEReflowVelocity(ConditionDomain(**ck['condition_domain']),ck['architecture'],ck['prior_std']).to(device)
    model.load_state_dict(ck['velocity_state_dict']);return model.eval(),ck
