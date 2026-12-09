"""Two-component mixture-conditioned score/velocity fields (variance, not std)."""
from dataclasses import dataclass,asdict
import math
import torch
from torch import nn
from .data import MixtureConfig
from .diffusion import DiffusionSchedule
from .flow import path_coefficients

CONDITION_NAMES=['mean_1','mean_2','variance_1','variance_2','weight_1']


@dataclass(frozen=True)
class ConditionDomain:
    mean_min: float=-4.
    mean_max: float=4.
    variance_min: float=.09
    variance_max: float=1.44
    weight_min: float=.1
    weight_max: float=.9

    def __post_init__(self):
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError('condition bounds must be finite')
        if not self.mean_min<self.mean_max or not 0<self.variance_min<self.variance_max or not 0<=self.weight_min<self.weight_max<=1:
            raise ValueError('invalid mean, variance or weight bounds')
        # Either labeling of a mixture must be represented by the same canonical domain.
        if not math.isclose(self.weight_min,1-self.weight_max,abs_tol=1e-6):
            raise ValueError('weight range must be symmetric around 0.5 for component exchange')

    def to_dict(self): return asdict(self)

    def feature_bounds(self):
        low=[self.mean_min]*2+[math.log(self.variance_min)]*2+[self.weight_min]
        high=[self.mean_max]*2+[math.log(self.variance_max)]*2+[self.weight_max]
        return torch.tensor(low),torch.tensor(high)

    def contains(self,c):
        low,high=self.feature_bounds()
        raw=c.detach().cpu().reshape(-1,5).clone()
        if not torch.isfinite(raw).all() or (raw[:,2:4]<=0).any():return False
        raw[:,2:4]=raw[:,2:4].log()
        return bool(((raw>=low-1e-6)&(raw<=high+1e-6)).all())


def canonical_condition(means,variances,weights):
    if not len(means)==len(variances)==len(weights)==2:
        raise ValueError('exactly two mixture components are supported')
    if not all(math.isfinite(v) for a in [means,variances,weights] for v in a):
        raise ValueError('mixture parameters must be finite')
    if any(v<=0 for v in variances) or any(v<0 for v in weights) or not math.isclose(sum(weights),1.,abs_tol=1e-6):
        raise ValueError('positive variances and nonnegative weights summing to one required')
    order=sorted(range(2),key=lambda k:(means[k],variances[k],weights[k]))
    i,j=order
    return torch.tensor([[means[i],means[j],variances[i],variances[j],weights[i]]],dtype=torch.float32)


def mixture_from_condition(c):
    m1,m2,v1,v2,w=c.detach().cpu().reshape(5).tolist()
    return MixtureConfig((m1,m2),(math.sqrt(v1),math.sqrt(v2)),(w,1-w))


def sample_conditions(count,domain,rng):
    if count<1:raise ValueError('count must be positive')
    uniform=torch.rand(count,5,generator=rng)
    means=domain.mean_min+(domain.mean_max-domain.mean_min)*uniform[:,:2]
    # Variance is log-uniform; means and mixture weight are uniform before canonical sorting.
    variances=torch.exp(math.log(domain.variance_min)+math.log(domain.variance_max/domain.variance_min)*uniform[:,2:4])
    w=domain.weight_min+(domain.weight_max-domain.weight_min)*uniform[:,4:5]
    swap=(means[:,0]>means[:,1])[:,None]
    m=torch.where(swap,means.flip(1),means)
    v=torch.where(swap,variances.flip(1),variances)
    return torch.cat([m,v,torch.where(swap,1-w,w)],dim=1)


def sample_condition_targets(c,rng):
    pick_first=torch.rand(len(c),1,generator=rng)<c[:,4:5]
    mean=torch.where(pick_first,c[:,0:1],c[:,1:2])
    variance=torch.where(pick_first,c[:,2:3],c[:,3:4])
    return mean+variance.sqrt()*torch.randn(len(c),1,generator=rng)


class ConditionalField(nn.Module):
    def __init__(self,kind,domain,width=96,depth=3,time_frequencies=4,diffusion=None):
        super().__init__()
        if kind not in ('vp','ve','linear','cosine'):raise ValueError('unknown conditional model kind')
        if min(width,depth)<1 or time_frequencies<0:raise ValueError('invalid architecture')
        self.kind=kind;self.domain=domain
        self.schedule=DiffusionSchedule(**diffusion) if diffusion else (DiffusionSchedule(kind) if kind in ('vp','ve') else None)
        if self.schedule and self.schedule.kind!=kind:raise ValueError('diffusion kind mismatch')
        self.architecture=dict(width=width,depth=depth,time_frequencies=time_frequencies)
        low,high=domain.feature_bounds()
        self.register_buffer('condition_low',low);self.register_buffer('condition_high',high)
        self.register_buffer('frequencies',2.**torch.arange(time_frequencies))
        layers=[];inputs=2+2*time_frequencies+5
        for _ in range(depth):
            layers.extend([nn.Linear(inputs,width),nn.SiLU()]);inputs=width
        layers.append(nn.Linear(width,1));self.net=nn.Sequential(*layers)

    def raw(self,x,t,c):
        if x.ndim!=2 or x.shape[1]!=1 or t.shape!=x.shape or c.ndim!=2 or c.shape[1]!=5 or len(c) not in (1,len(x)):
            raise ValueError('expected x,t [N,1] and conditions [1,5] or [N,5]')
        features=torch.cat([c[:,:2],c[:,2:4].log(),c[:,4:5]],dim=1)
        features=2*(features-self.condition_low)/(self.condition_high-self.condition_low)-1
        features=features.expand(len(x),-1)
        if self.schedule:
            alpha,sigma=self.schedule.kernel(t)
            x=x/(alpha.square()+sigma.square()).sqrt()
        phase=2*math.pi*t*self.frequencies
        return self.net(torch.cat([x,t,phase.sin(),phase.cos(),features],dim=1))

    def forward(self,x,t,c):
        raw=self.raw(x,t,c)
        if self.schedule:
            if torch.any((t<=0)|(t>1)):raise ValueError('score time must be in (0,1]')
            return -raw/self.schedule.kernel(t)[1]
        return raw


def training_batch(kind,count,domain,rng,epsilon=.001,device='cpu',schedule=None):
    c=sample_conditions(count,domain,rng)
    y=sample_condition_targets(c,rng)
    z=torch.randn(count,1,generator=rng)
    t=torch.rand(count,1,generator=rng)
    if kind in ('vp','ve'):
        t=epsilon+(1-epsilon)*t
        schedule=schedule or DiffusionSchedule(kind)
        a,b=schedule.kernel(t);x=a*y+b*z;target=z
    elif kind in ('linear','cosine'):
        a,b,da,db=path_coefficients(t,kind);x=a*z+b*y;target=da*z+db*y
    else:raise ValueError('unknown kind')
    return tuple(v.to(device) for v in (x,t,c,target))


def load_conditional(path,device='cpu'):
    ckpt=torch.load(path,map_location=device,weights_only=True)
    if ckpt.get('format_version')!=4 or ckpt.get('model_type')!='mixture_conditional_field' or ckpt.get('condition_names')!=CONDITION_NAMES:
        raise ValueError('expected a mixture conditional checkpoint from training.train_conditional')
    domain=ConditionDomain(**ckpt['condition_domain'])
    model=ConditionalField(ckpt['kind'],domain,**ckpt['architecture'],diffusion=ckpt['diffusion']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval(),ckpt


class BoundConditional:
    """Freeze a selected mixture during generation; adapt existing score/FM samplers."""
    def __init__(self,model,condition):
        self.model=model;self.condition=condition
        self.schedule=model.schedule
    def __call__(self,x,t):
        return self.model(x,t,self.condition.to(device=x.device,dtype=x.dtype))
