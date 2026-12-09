"""Train independent VP and VE score networks; no endpoint-pair interpolation."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import torch
from .data import add_mixture_arguments, selected_mixtures
from .diffusion import DiffusionSchedule, DiffusionScore, noising_batch


@torch.no_grad()
def evaluate(model,batch):
    x,tau,noise = batch
    return ((model.predict_noise(x,tau)-noise)**2).mean().item()


def train_one(name,config,schedule,args,output,device):
    torch.manual_seed(args.seed)
    architecture = dict(width=args.width,depth=args.depth,time_frequencies=4)
    model = DiffusionScore(schedule,**architecture).to(device)
    opt = torch.optim.Adam(model.parameters(),lr=args.lr)
    rng = torch.Generator().manual_seed(args.seed+1)
    val = noising_batch(config,schedule,args.validation_size,
                       torch.Generator().manual_seed(args.seed+2),args.time_epsilon,device)
    initial = evaluate(model,val)
    output.mkdir(parents=True)
    settings = dict(preset=name,mixture=config.to_dict(),diffusion=schedule.to_dict(),
                    architecture=architecture,seed=args.seed,steps=args.steps,
                    batch_size=args.batch_size,validation_size=args.validation_size,
                    lr=args.lr,time_epsilon=args.time_epsilon,threads=args.threads,
                    device=str(device),torch_version=str(torch.__version__),
                    score_parameterization='noise',time_direction='tau: data 0 -> noise 1',
                    input_preconditioning='x/sqrt(alpha(tau)^2+sigma(tau)^2)',
                    loss='E[(epsilon_theta(x_tau,tau)-epsilon)^2]')
    (output/'config.json').write_text(json.dumps(settings,indent=2)+'\n')
    print(f'[{name}/{schedule.kind}] initial validation noise MSE={initial:.6f}',flush=True)
    with (output/'loss.csv').open('w',newline='') as f:
        writer = csv.writer(f); writer.writerow(['step','train_noise_mse','val_noise_mse'])
        writer.writerow([0,'',initial])
        for step in range(1,args.steps+1):
            model.train()
            x,tau,noise = noising_batch(config,schedule,args.batch_size,rng,args.time_epsilon,device)
            loss = ((model.predict_noise(x,tau)-noise)**2).mean()
            if not math.isfinite(loss.item()):
                raise FloatingPointError(f'non-finite loss at {step}')
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step % args.log_every == 0 or step == args.steps:
                model.eval(); validation = evaluate(model,val)
                writer.writerow([step,loss.item(),validation]); f.flush()
                print(f'[{name}/{schedule.kind}] {step}/{args.steps} val={validation:.6f}',flush=True)
    model.eval(); final = evaluate(model,val)
    torch.save(dict(format_version=2,model_type='diffusion_score',**settings,
                    score_state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}),output/'score.pt')
    (output/'summary.json').write_text(json.dumps(dict(initial_noise_mse=initial,final_noise_mse=final),indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_mixture_arguments(parser,allow_all=True)
    parser.add_argument('--sde',choices=['vp','ve','both'],default='both')
    parser.add_argument('--steps',type=int,default=5000)
    parser.add_argument('--batch-size',type=int,default=512)
    parser.add_argument('--validation-size',type=int,default=8192)
    parser.add_argument('--width',type=int,default=64)
    parser.add_argument('--depth',type=int,default=3)
    parser.add_argument('--lr',type=float,default=1e-3)
    parser.add_argument('--time-epsilon',type=float,default=1e-3)
    parser.add_argument('--beta-min',type=float,default=.1)
    parser.add_argument('--beta-max',type=float,default=20.)
    parser.add_argument('--sigma-min',type=float,default=.01)
    parser.add_argument('--sigma-max',type=float,default=20.)
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--log-every',type=int,default=250)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    try:
        mixtures=selected_mixtures(args)
        kinds=['vp','ve'] if args.sde=='both' else [args.sde]
        schedules=[DiffusionSchedule(k,args.beta_min,args.beta_max,args.sigma_min,args.sigma_max) for k in kinds]
        for key in ['steps','batch_size','validation_size','width','depth','log_every','threads']:
            if getattr(args,key)<1: raise ValueError(f'{key} must be positive')
        if not math.isfinite(args.lr) or args.lr<=0 or not 0<args.time_epsilon<1:
            raise ValueError('require finite positive lr and 0 < time-epsilon < 1')
    except ValueError as e: parser.error(str(e))
    output=args.output or Path('training-runs')/'vp-ve'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if output.exists(): parser.error('output already exists')
    cuda=torch.cuda.is_available()
    device=args.device
    if device=='auto': device='cuda' if cuda else ('mps' if torch.backends.mps.is_available() else 'cpu')
    if device=='cuda' and not cuda: parser.error('CUDA unavailable')
    if device=='mps' and not torch.backends.mps.is_available(): parser.error('MPS unavailable')
    torch.set_num_threads(args.threads)
    print(f'Device: {device}; CUDA available: {cuda}',flush=True)
    for name,config in mixtures.items():
        for schedule in schedules:
            train_one(name,config,schedule,args,output/name/schedule.kind,torch.device(device))
    print(f'Saved VP/VE scores to {output}',flush=True)


if __name__=='__main__': main()
