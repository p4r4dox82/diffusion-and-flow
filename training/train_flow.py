"""Train velocity by conditional flow matching on linear and/or cosine/sine paths."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import torch
from .data import add_mixture_arguments, selected_mixtures
from .flow import flow_batch
from .models import ScalarField


@torch.no_grad()
def evaluate(model,batch):
    x,t,velocity = batch
    return ((model(x,t)-velocity)**2).mean().item()


def train_one(name,config,args,output,device,path):
    torch.manual_seed(args.seed)
    architecture = dict(width=args.width,depth=args.depth,time_frequencies=4)
    model = ScalarField(**architecture).to(device)
    opt = torch.optim.Adam(model.parameters(),lr=args.lr)
    rng = torch.Generator().manual_seed(args.seed+1)
    val = flow_batch(config,args.validation_size,torch.Generator().manual_seed(args.seed+2),device,path)
    initial = evaluate(model,val)
    output.mkdir(parents=True)
    settings = dict(preset=name,mixture=config.to_dict(),schedule='linear_noise_to_data' if path=='linear' else 'trigonometric_noise_to_data',path=path,
                    architecture=architecture,seed=args.seed,steps=args.steps,
                    batch_size=args.batch_size,validation_size=args.validation_size,
                    lr=args.lr,threads=args.threads,
                    device=str(device),torch_version=str(torch.__version__),
                    time_direction='t: noise 0 -> data 1',coupling='independent',
                    loss='E[(v_phi(x_t,t)-(a_dot*z+b_dot*y))^2]')
    (output/'config.json').write_text(json.dumps(settings,indent=2)+'\n')
    print(f'[{name}/flow/{path}] initial validation velocity MSE={initial:.6f}',flush=True)
    with (output/'loss.csv').open('w',newline='') as f:
        writer = csv.writer(f); writer.writerow(['step','train_velocity_mse','val_velocity_mse'])
        writer.writerow([0,'',initial])
        for step in range(1,args.steps+1):
            model.train()
            x,t,velocity = flow_batch(config,args.batch_size,rng,device,path)
            loss = ((model(x,t)-velocity)**2).mean()
            if not math.isfinite(loss.item()):
                raise FloatingPointError(f'non-finite loss at {step}')
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step % args.log_every == 0 or step == args.steps:
                model.eval(); validation = evaluate(model,val)
                writer.writerow([step,loss.item(),validation]); f.flush()
                print(f'[{name}/flow/{path}] {step}/{args.steps} val={validation:.6f}',flush=True)
    model.eval(); final = evaluate(model,val)
    torch.save(dict(format_version=3,model_type='flow_velocity',**settings,
                    velocity_state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}),output/'velocity.pt')
    (output/'summary.json').write_text(json.dumps(dict(initial_velocity_mse=initial,final_velocity_mse=final),indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_mixture_arguments(parser,allow_all=True)
    parser.add_argument('--path',choices=['linear','cosine','both'],default='cosine')
    parser.add_argument('--steps',type=int,default=5000)
    parser.add_argument('--batch-size',type=int,default=512)
    parser.add_argument('--validation-size',type=int,default=8192)
    parser.add_argument('--width',type=int,default=64)
    parser.add_argument('--depth',type=int,default=3)
    parser.add_argument('--lr',type=float,default=1e-3)
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--log-every',type=int,default=250)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    try:
        mixtures=selected_mixtures(args)
        for key in ['steps','batch_size','validation_size','width','depth','log_every','threads']:
            if getattr(args,key)<1: raise ValueError(f'{key} must be positive')
        if not math.isfinite(args.lr) or args.lr<=0:
            raise ValueError('require finite positive lr')
    except ValueError as e: parser.error(str(e))
    output=args.output or Path('training-runs')/'flow'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if output.exists(): parser.error('output already exists')
    cuda=torch.cuda.is_available()
    device=args.device
    if device=='auto': device='cuda' if cuda else ('mps' if torch.backends.mps.is_available() else 'cpu')
    if device=='cuda' and not cuda: parser.error('CUDA unavailable')
    if device=='mps' and not torch.backends.mps.is_available(): parser.error('MPS unavailable')
    torch.set_num_threads(args.threads)
    print(f'Device: {device}; CUDA available: {cuda}',flush=True)
    for name,config in mixtures.items():
        for path in (['linear','cosine'] if args.path=='both' else [args.path]):
            destination=output/name/path if args.path=='both' else output/name
            train_one(name,config,args,destination,torch.device(device),path)
    print(f'Saved Flow Matching velocities to {output}',flush=True)


if __name__=='__main__': main()
