"""Train one VP/VE/linear-FM/cosine-FM model over a continuum of two-Gaussian targets."""
import argparse
import csv
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import torch
from .conditional import ConditionDomain,ConditionalField,CONDITION_NAMES,training_batch
from .diffusion import DiffusionSchedule


@torch.no_grad()
def evaluate(model,batch):
    x,t,c,target=batch
    return ((model.raw(x,t,c)-target)**2).mean().item()


def train_one(kind,domain,args,output,device):
    torch.manual_seed(args.seed)
    architecture=dict(width=args.width,depth=args.depth,time_frequencies=4)
    schedule=DiffusionSchedule(kind,args.beta_min,args.beta_max,args.sigma_min,args.sigma_max) if kind in ('vp','ve') else None
    model=ConditionalField(kind,domain,**architecture,diffusion=schedule.to_dict() if schedule else None).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=args.lr)
    rng=torch.Generator().manual_seed(args.seed+1)
    val=training_batch(kind,args.validation_size,domain,torch.Generator().manual_seed(args.seed+2),args.time_epsilon,device,schedule)
    initial=evaluate(model,val)
    settings=dict(kind=kind,condition_names=CONDITION_NAMES,condition_domain=domain.to_dict(),
                  condition_sampling='means uniform then sorted with components; variance log-uniform; weight uniform',
                  architecture=architecture,diffusion=schedule.to_dict() if schedule else None,
                  seed=args.seed,steps=args.steps,batch_size=args.batch_size,lr=args.lr,
                  validation_size=args.validation_size,time_epsilon=args.time_epsilon if schedule else 0.,
                  device=str(device),threads=args.threads,torch_version=str(torch.__version__),
                  condition_parameterization='variance (not std), canonical component order',
                  loss='conditional noise MSE' if schedule else 'conditional velocity MSE')
    output.mkdir(parents=True)
    (output/'config.json').write_text(json.dumps(settings,indent=2)+'\n')
    print(f'[{kind}] initial held-out loss={initial:.6f}',flush=True)
    with (output/'loss.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['step','train_mse','validation_mse']);writer.writerow([0,'',initial])
        for step in range(1,args.steps+1):
            model.train()
            x,t,c,target=training_batch(kind,args.batch_size,domain,rng,args.time_epsilon,device,schedule)
            loss=((model.raw(x,t,c)-target)**2).mean()
            if not torch.isfinite(loss):raise FloatingPointError(f'{kind}: non-finite loss at step {step}')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if step%args.log_every==0 or step==args.steps:
                model.eval();value=evaluate(model,val)
                writer.writerow([step,loss.item(),value]);f.flush()
                print(f'[{kind}] {step}/{args.steps} held-out loss={value:.6f}',flush=True)
    model.eval();final=evaluate(model,val)
    torch.save(dict(format_version=4,model_type='mixture_conditional_field',**settings,
                    state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}),output/'model.pt')
    (output/'summary.json').write_text(json.dumps(dict(initial_mse=initial,final_mse=final),indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',nargs='+',choices=['vp','ve','linear','cosine'],default=['vp','ve','linear','cosine'])
    parser.add_argument('--mean-range',nargs=2,type=float,default=[-4.,4.])
    parser.add_argument('--variance-range',nargs=2,type=float,default=[.09,1.44])
    parser.add_argument('--weight-range',nargs=2,type=float,default=[.1,.9])
    parser.add_argument('--steps',type=int,default=20000)
    parser.add_argument('--batch-size',type=int,default=512)
    parser.add_argument('--validation-size',type=int,default=8192)
    parser.add_argument('--width',type=int,default=96)
    parser.add_argument('--depth',type=int,default=3)
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--time-epsilon',type=float,default=.001)
    parser.add_argument('--beta-min',type=float,default=.1)
    parser.add_argument('--beta-max',type=float,default=20.)
    parser.add_argument('--sigma-min',type=float,default=.01)
    parser.add_argument('--sigma-max',type=float,default=20.)
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--log-every',type=int,default=1000)
    parser.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    try:
        domain=ConditionDomain(*args.mean_range,*args.variance_range,*args.weight_range)
        for kind in ('vp','ve'):DiffusionSchedule(kind,args.beta_min,args.beta_max,args.sigma_min,args.sigma_max)
        for key in ['steps','batch_size','validation_size','width','depth','threads','log_every']:
            if getattr(args,key)<1:raise ValueError(f'{key} must be positive')
        if not math.isfinite(args.lr) or args.lr<=0 or not 0<args.time_epsilon<1:raise ValueError('invalid lr or time cutoff')
        if len(set(args.models))!=len(args.models):raise ValueError('duplicate model kind')
    except ValueError as e:parser.error(str(e))
    output=args.output or Path('training-runs/conditional')/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if output.exists():parser.error('output already exists; existing models are never overwritten')
    cuda=torch.cuda.is_available();device=args.device
    if device=='auto':device='cuda' if cuda else ('mps' if torch.backends.mps.is_available() else 'cpu')
    if device=='cuda' and not cuda:parser.error('CUDA unavailable')
    if device=='mps' and not torch.backends.mps.is_available():parser.error('MPS unavailable')
    torch.set_num_threads(args.threads)
    print(f'Device={device}; CUDA={cuda}; models={args.models}; steps per model={args.steps}',flush=True)
    for kind in args.models:train_one(kind,domain,args,output/kind,torch.device(device))
    print(f'Saved conditional models to {output}',flush=True)


if __name__=='__main__':main()
