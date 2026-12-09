"""VP/VE forward noising in tau: data at 0, approximate Gaussian prior at 1."""
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
from .models import ScalarField


@dataclass(frozen=True)
class DiffusionSchedule:
    kind: str = 'vp'
    beta_min: float = .1
    beta_max: float = 20.
    sigma_min: float = .01
    sigma_max: float = 20.

    def __post_init__(self):
        if self.kind not in ('vp', 've'):
            raise ValueError('kind must be vp or ve')
        if not all(math.isfinite(x) for x in (self.beta_min,self.beta_max,self.sigma_min,self.sigma_max)):
            raise ValueError('schedule parameters must be finite')
        if not 0 < self.beta_min <= self.beta_max or not 0 < self.sigma_min < self.sigma_max:
            raise ValueError('require 0 < beta_min <= beta_max and 0 < sigma_min < sigma_max')

    def kernel(self, tau):
        """Conditional mean multiplier and std, starting at exact clean data."""
        if self.kind == 'vp':
            integrated_beta = self.beta_min*tau + .5*(self.beta_max-self.beta_min)*tau.square()
            alpha = torch.exp(-.5*integrated_beta)
            sigma = (-torch.expm1(-integrated_beta)).clamp_min(0).sqrt()
        else:
            # Integrated VE diffusion variance is sigma_min^2 (r^(2 tau)-1).
            # This explicit convention has zero conditional variance at tau=0.
            log_r = math.log(self.sigma_max/self.sigma_min)
            alpha = torch.ones_like(tau)
            sigma = self.sigma_min * torch.expm1(2*log_r*tau).clamp_min(0).sqrt()
        return alpha, sigma

    def coefficients(self, x, tau):
        """Forward drift f(x,tau) and squared diffusion g(tau)^2."""
        if self.kind == 'vp':
            beta = self.beta_min + (self.beta_max-self.beta_min)*tau
            return -.5*beta*x, beta
        log_r = math.log(self.sigma_max/self.sigma_min)
        return torch.zeros_like(x), 2*log_r*self.sigma_min**2*torch.exp(2*log_r*tau)

    @property
    def prior_std(self):
        # VP uses its stationary Gaussian; VE uses the terminal kernel scale.
        return 1. if self.kind == 'vp' else math.sqrt(self.sigma_max**2-self.sigma_min**2)

    def to_dict(self):
        return asdict(self)


class DiffusionScore(nn.Module):
    def __init__(self, schedule, **architecture):
        super().__init__()
        self.schedule = schedule
        self.noise_field = ScalarField(**architecture)

    def predict_noise(self, x, tau):
        alpha, sigma = self.schedule.kernel(tau)
        # Deterministic input preconditioning, not interpolation or marginal evaluation.
        scale = (alpha.square()+sigma.square()).sqrt()
        return self.noise_field(x/scale, tau)

    def forward(self, x, tau):
        if torch.any((tau <= 0) | (tau > 1)):
            raise ValueError('score evaluation requires 0 < tau <= 1')
        _, sigma = self.schedule.kernel(tau)
        return -self.predict_noise(x,tau)/sigma


def noising_batch(config, schedule, count, generator, epsilon, device='cpu'):
    from .data import sample_target
    y,_ = sample_target(config,count,generator)
    noise = torch.randn(count,1,generator=generator)
    tau = epsilon + (1-epsilon)*torch.rand(count,1,generator=generator)
    alpha,sigma = schedule.kernel(tau)
    return tuple(v.to(device) for v in (alpha*y+sigma*noise,tau,noise))


def load_score(path, device='cpu'):
    ckpt = torch.load(path,map_location=device,weights_only=True)
    if ckpt.get('format_version') != 2 or ckpt.get('model_type') != 'diffusion_score':
        raise ValueError('expected a VP/VE score checkpoint from training.train_score; legacy linear models are incompatible')
    schedule = DiffusionSchedule(**ckpt['diffusion'])
    model = DiffusionScore(schedule,**ckpt['architecture']).to(device)
    model.load_state_dict(ckpt['score_state_dict'])
    return model.eval(),ckpt
