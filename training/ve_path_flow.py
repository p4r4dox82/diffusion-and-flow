"""Conditional Flow Matching on the reversed, clean-start VE noising path."""
import torch
from torch import nn
from .conditional import ConditionalField,ConditionDomain,training_batch
from .diffusion import DiffusionSchedule

class VEPathVelocity(nn.Module):
    def __init__(self,domain,architecture=None,diffusion=None):
        super().__init__()
        self.domain=domain;self.architecture=architecture or dict(width=96,depth=3,time_frequencies=4)
        self.schedule=DiffusionSchedule(**diffusion) if diffusion else DiffusionSchedule('ve')
        if self.schedule.kind!='ve':raise ValueError('VE schedule required')
        # Reuse only the conditional MLP architecture, not a linear FM path or weights.
        self.field=ConditionalField('linear',domain,**self.architecture)
    def scale(self,u):
        tau=1-u
        if torch.any((tau<=0)|(tau>1)):raise ValueError('VE path velocity requires 0 <= u < 1')
        _,sigma=self.schedule.kernel(tau)
        _,g2=self.schedule.coefficients(torch.zeros_like(u),tau)
        return .5*g2/sigma
    def normalized_velocity(self,x,u,c):
        _,sigma=self.schedule.kernel(1-u)
        return self.field.raw(x/(1+sigma.square()).sqrt(),u,c)
    def forward(self,x,u,c):return self.scale(u)*self.normalized_velocity(x,u,c)


def velocity_batch(count,domain,rng,epsilon,device,schedule):
    x,tau,c,noise=training_batch('ve',count,domain,rng,epsilon,device,schedule)
    # x_u = y + sigma(1-u)*noise; d x_u/du = -sigma'(1-u)*noise.
    # Dividing physical velocity MSE by sigma'(1-u)^2 gives target -noise.
    return x,1-tau,c,-noise


def load_ve_flow(path,device='cpu'):
    ck=torch.load(path,map_location=device,weights_only=True)
    if ck.get('model_type')!='conditional_ve_path_velocity' or ck.get('format_version')!=1:
        raise ValueError('Expected VE-path Flow Matching checkpoint')
    model=VEPathVelocity(ConditionDomain(**ck['condition_domain']),ck['architecture'],ck['diffusion']).to(device)
    model.load_state_dict(ck['velocity_state_dict']);return model.eval(),ck
