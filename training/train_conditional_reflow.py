"""Train conditional Reflow over the same mixture domain as a conditional FM teacher.
Teacher endpoints are computed by Heun integration; no analytic transport is substituted.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import time
from pathlib import Path
import torch
from .conditional import ConditionalField, CONDITION_NAMES, load_conditional, sample_conditions


@torch.inference_mode()
def endpoints(model, z, conditions, steps, chunk=4096):
    result=[]
    dt=1/steps
    for x,c in zip(z.split(chunk),conditions.split(chunk)):
        x=x.clone()
        for i in range(steps):
            t=torch.full_like(x,i/steps)
            v=model.raw(x,t,c)
            proposal=x+dt*v
            x=x+.5*dt*(v+model.raw(proposal,t+dt,c))
        if not torch.isfinite(x).all():raise FloatingPointError('Non-finite teacher endpoint')
        result.append(x)
    return torch.cat(result)


def make_pairs(model,count,seed,steps,device):
    rng=torch.Generator().manual_seed(seed)
    c=sample_conditions(count,model.domain,rng).to(device)
    z=torch.randn(count,1,generator=rng).to(device)
    y=endpoints(model,z,c,steps)
    return z,y,c


def batch(pairs,count,rng,device):
    z,y,c=pairs
    ids=torch.randint(len(z),(count,),generator=rng).to(device)
    t=torch.rand(count,1,generator=rng).to(device)
    return (1-t)*z[ids]+t*y[ids],t,c[ids],y[ids]-z[ids]


@torch.no_grad()
def mse(model,data):
    x,t,c,target=data
    return (model.raw(x,t,c)-target).square().mean().item()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher',type=Path,default=Path('training-runs/conditional-baseline/cosine/model.pt'))
    parser.add_argument('--output',type=Path,default=Path('training-runs/conditional-reflow-web'))
    parser.add_argument('--train-pairs',type=int,default=65536)
    parser.add_argument('--validation-pairs',type=int,default=8192)
    parser.add_argument('--steps',type=int,default=20000)
    parser.add_argument('--teacher-steps',type=int,default=256)
    parser.add_argument('--batch-size',type=int,default=512)
    parser.add_argument('--lr',type=float,default=3e-4)
    parser.add_argument('--rounds',type=int,default=1)
    parser.add_argument('--seed',type=int,default=20261209)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
    args=parser.parse_args()
    for name in ['train_pairs','validation_pairs','steps','teacher_steps','batch_size','rounds','threads']:
        if getattr(args,name)<1:parser.error(f'{name} must be positive')
    if not math.isfinite(args.lr) or args.lr<=0:parser.error('lr must be finite and positive')
    if args.output.exists():parser.error('Output exists; choose a new directory. Existing checkpoints are not overwritten.')
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed)
    teacher,ck=load_conditional(args.teacher,args.device)
    if ck['kind'] not in ('linear','cosine'):parser.error('Teacher must be a conditional FM velocity model')
    device=torch.device(args.device)
    args.output.mkdir(parents=True)
    original_teacher=args.teacher
    print(f'Device={device}; CUDA={torch.cuda.is_available()}; teacher={args.teacher}; rounds={args.rounds}',flush=True)
    for round_id in range(1,args.rounds+1):
        output=args.output/f'round-{round_id}';output.mkdir()
        began=time.monotonic()
        print(f'Round {round_id}: generating {args.train_pairs} training pairs, Heun {args.teacher_steps}',flush=True)
        train=make_pairs(teacher,args.train_pairs,args.seed+round_id*10,args.teacher_steps,device)
        print(f'Round {round_id}: generating independent validation pairs',flush=True)
        validation=make_pairs(teacher,args.validation_pairs,args.seed+round_id*10+1,args.teacher_steps,device)
        # Step doubling on held-out endpoints quantifies teacher integration error.
        z,y,c=validation
        refined=endpoints(teacher,z[:512],c[:512],2*args.teacher_steps)
        error=(y[:512]-refined).abs()
        integration=dict(mean_absolute_error=error.mean().item(),max_absolute_error=error.max().item(),reference_steps=2*args.teacher_steps,count=512)
        if integration['mean_absolute_error']>.01:raise RuntimeError(f'Teacher integration needs refinement: {integration}')
        torch.save(dict(train_z=train[0].cpu(),train_y=train[1].cpu(),train_condition=train[2].cpu(),validation_z=z.cpu(),validation_y=y.cpu(),validation_condition=c.cpu()),output/'pairs.pt')
        model=ConditionalField('linear',teacher.domain,**teacher.architecture).to(device)
        model.load_state_dict(copy.deepcopy(teacher.state_dict()))
        model.train();opt=torch.optim.Adam(model.parameters(),lr=args.lr)
        rng=torch.Generator().manual_seed(args.seed+round_id*10+2)
        val=batch(validation,8192,torch.Generator().manual_seed(args.seed+round_id*10+3),device)
        initial=mse(model,val)
        print(f'Pairs prepared in {time.monotonic()-began:.1f}s; step-doubling MAE={integration["mean_absolute_error"]:.3g}; initial MSE={initial:.6f}',flush=True)
        history=[]
        with (output/'loss.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['step','train_mse','validation_mse']);writer.writerow([0,'',initial])
            for step in range(1,args.steps+1):
                lr=args.lr*(.1+.9*.5*(1+math.cos(math.pi*(step-1)/args.steps)))
                for group in opt.param_groups:group['lr']=lr
                x,t,c,target=batch(train,args.batch_size,rng,device)
                loss=(model.raw(x,t,c)-target).square().mean()
                if not torch.isfinite(loss):raise FloatingPointError('Non-finite student loss')
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%1000==0 or step==args.steps:
                    value=mse(model,val);history.append(dict(step=step,validation_mse=value))
                    writer.writerow([step,loss.item(),value]);f.flush()
                    print(f'Round {round_id}: {step}/{args.steps} held-out MSE={value:.6f}, elapsed={time.monotonic()-began:.1f}s',flush=True)
        settings=dict(kind='linear',condition_names=CONDITION_NAMES,condition_domain=teacher.domain.to_dict(),architecture=teacher.architecture,diffusion=None,
                      coupling='conditional_teacher_flow',reflow_round=round_id,steps=args.steps,time_epsilon=0.,seed=args.seed,
                      teacher_checkpoint=str(original_teacher),teacher_sha256=hashlib.sha256(original_teacher.read_bytes()).hexdigest(),teacher_training_steps=ck['steps'],
                      teacher_steps=args.teacher_steps,teacher_solver='heun',train_pairs=args.train_pairs,validation_pairs=args.validation_pairs,
                      batch_size=args.batch_size,lr=args.lr,lr_schedule='cosine decay to 0.1x',device=str(device),torch_version=str(torch.__version__),
                      loss='conditional paired velocity MSE',teacher_integration_validation=integration)
        final=mse(model,val)
        torch.save(dict(format_version=4,model_type='mixture_conditional_field',**settings,state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}),output/'model.pt')
        (output/'config.json').write_text(json.dumps(settings,indent=2)+'\n')
        (output/'summary.json').write_text(json.dumps(dict(initial_mse=initial,final_mse=final,history=history,seconds=time.monotonic()-began),indent=2)+'\n')
        teacher=model.eval();ck=settings;original_teacher=output/'model.pt'
        print(f'Saved {original_teacher}',flush=True)


if __name__=='__main__':main()
