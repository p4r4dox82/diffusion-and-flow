"""Conditional flow matching on linear or cosine/sine noise-to-data paths."""
import math
import numpy as np
import torch
from .data import sample_target
from .models import ScalarField


def path_coefficients(t,path='cosine'):
    if path=='linear':
        return 1-t,t,-torch.ones_like(t),torch.ones_like(t)
    if path!='cosine':
        raise ValueError('path must be linear or cosine')
    phase=(math.pi/2)*t
    a,b=phase.cos(),phase.sin()
    da,db=-(math.pi/2)*phase.sin(),(math.pi/2)*phase.cos()
    return a,b,da,db


def flow_batch(config,count,generator,device='cpu',path='cosine'):
    y,_=sample_target(config,count,generator)
    z=torch.randn(count,1,generator=generator)
    t=torch.rand(count,1,generator=generator)
    a,b,da,db=path_coefficients(t,path)
    return tuple(v.to(device) for v in (a*z+b*y,t,da*z+db*y))


def load_flow(path,device='cpu'):
    ckpt=torch.load(path,map_location=device,weights_only=True)
    if ckpt.get('format_version')!=3 or ckpt.get('model_type')!='flow_velocity' or ckpt.get('schedule') not in ('trigonometric_noise_to_data','linear_noise_to_data'):
        raise ValueError('expected a linear or cosine/sine FM checkpoint from training.train_flow')
    model=ScalarField(**ckpt['architecture']).to(device)
    model.load_state_dict(ckpt['velocity_state_dict'])
    return model.eval(),ckpt


@torch.inference_mode()
def simulate_flow(model,initial,times,trace_indices,ode_solver='heun',snapshot_indices=None):
    times=np.asarray(times)
    if ode_solver not in ('euler','heun'):
        raise ValueError('unknown ODE solver')
    if initial.device.type!='cpu' or initial.ndim!=2 or initial.shape[1]!=1:
        raise ValueError('expected CPU initial tensor [N,1]')
    if times.ndim!=1 or len(times)<2 or not np.all(np.isfinite(times)) or not np.all(np.diff(times)>0) or times[0]<0 or times[-1]>1:
        raise ValueError('times must increase in [0,1]')
    indices=[] if snapshot_indices is None else list(snapshot_indices)
    slots={step:j for j,step in enumerate(indices)}
    snapshots=np.empty((len(indices),len(initial)),dtype=np.float32)
    x=initial.clone()
    paths=np.empty((len(times),len(trace_indices)),dtype=np.float32)
    paths[0]=x[trace_indices,0].numpy()
    if 0 in slots: snapshots[slots[0]]=x[:,0].numpy()
    for i,(t,next_t) in enumerate(zip(times[:-1],times[1:]),1):
        dt=float(next_t-t)
        v=model(x,torch.full_like(x,float(t)))
        proposal=x+dt*v
        x=proposal if ode_solver=='euler' else x+.5*dt*(v+model(proposal,torch.full_like(x,float(next_t))))
        if not torch.isfinite(x).all():
            raise FloatingPointError(f'non-finite flow sample at t={next_t}; nothing clipped')
        paths[i]=x[trace_indices,0].numpy()
        if i in slots: snapshots[slots[i]]=x[:,0].numpy()
    return x[:,0].numpy(),paths,snapshots
