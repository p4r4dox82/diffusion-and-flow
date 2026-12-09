"""Conditional velocity learning on the reversed VP diffusion path."""
import torch
from torch import nn
from .conditional import ConditionalField, ConditionDomain, training_batch
from .diffusion import DiffusionSchedule


class VPPathVelocity(nn.Module):
    def __init__(self,domain,architecture=None,diffusion=None):
        super().__init__()
        self.domain=domain
        self.architecture=architecture or dict(width=96,depth=3,time_frequencies=4)
        self.schedule=DiffusionSchedule(**diffusion) if diffusion else DiffusionSchedule('vp')
        if self.schedule.kind!='vp':raise ValueError('VP schedule required')
        self.field=ConditionalField('linear',domain,**self.architecture)

    def coefficients(self,x,u):
        tau=1-u
        if torch.any((tau<=0)|(tau>1)):raise ValueError('VP path requires 0 <= u < 1')
        _,sigma=self.schedule.kernel(tau)
        _,beta=self.schedule.coefficients(x,tau)
        return .5*beta*x,.5*beta/sigma

    def normalized_velocity(self,x,u,c):
        alpha,sigma=self.schedule.kernel(1-u)
        return self.field.raw(x/(alpha.square()+sigma.square()).sqrt(),u,c)

    def forward(self,x,u,c):
        offset,scale=self.coefficients(x,u)
        return offset+scale*self.normalized_velocity(x,u,c)


def velocity_batch(count,domain,rng,epsilon,device,schedule):
    x,tau,c,noise=training_batch('vp',count,domain,rng,epsilon,device,schedule)
    # d x/du = beta*x/2 - beta*noise/(2*sigma).
    # Regress h=(v-beta*x/2)/(beta/(2*sigma)) against -noise.
    return x,1-tau,c,-noise


def load_vp_flow(path,device='cpu'):
    checkpoint=torch.load(path,map_location=device,weights_only=True)
    if checkpoint.get('model_type')!='conditional_vp_path_velocity' or checkpoint.get('format_version')!=1:
        raise ValueError('Expected VP-path Flow Matching checkpoint')
    model=VPPathVelocity(ConditionDomain(**checkpoint['condition_domain']),checkpoint['architecture'],checkpoint['diffusion']).to(device)
    model.load_state_dict(checkpoint['velocity_state_dict'])
    return model.eval(),checkpoint
