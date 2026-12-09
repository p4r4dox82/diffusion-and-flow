"""One Reflow round using deterministic endpoint pairs from a frozen FM teacher."""
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from .flow import load_flow,simulate_flow
from .models import ScalarField


@torch.inference_mode()
def generate_pairs(teacher,count,seed,steps,chunk_size=2048):
    z=torch.randn(count,1,generator=torch.Generator().manual_seed(seed))
    ends=[]
    times=np.linspace(0,1,steps+1)
    for chunk in z.split(chunk_size):
        end,_,_=simulate_flow(teacher,chunk,times,[],ode_solver='heun')
        ends.append(torch.from_numpy(end).reshape(-1,1))
    return z,torch.cat(ends)


def paired_batch(z,y,count,rng,device):
    ids=torch.randint(len(z),(count,),generator=rng)
    t=torch.rand(count,1,generator=rng)
    source,target=z[ids],y[ids]
    return tuple(v.to(device) for v in ((1-t)*source+t*target,t,target-source))


@torch.no_grad()
def evaluate(model,batch):
    x,t,v=batch
    return ((model(x,t)-v)**2).mean().item()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=5000)
    parser.add_argument('--train-pairs',type=int,default=16384)
    parser.add_argument('--validation-pairs',type=int,default=4096)
    parser.add_argument('--validation-size',type=int,default=8192)
    parser.add_argument('--teacher-steps',type=int,default=512)
    parser.add_argument('--batch-size',type=int,default=512)
    parser.add_argument('--lr',type=float,default=1e-3)
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--log-every',type=int,default=1000)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--init',choices=['teacher','fresh'],default='teacher')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    for key in ['steps','train_pairs','validation_pairs','validation_size','teacher_steps','batch_size','log_every','threads']:
        if getattr(args,key)<1: parser.error(f'{key} must be positive')
    if not math.isfinite(args.lr) or args.lr<=0: parser.error('lr must be finite and positive')
    output=args.output or Path('training-runs/reflow')/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if output.exists(): parser.error('output exists; choose a new directory')
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed)
    teacher,ckpt=load_flow(args.teacher,'cpu')
    print(f'[{ckpt["preset"]}] generating frozen teacher pairs (Heun {args.teacher_steps} steps)',flush=True)
    z,y=generate_pairs(teacher,args.train_pairs,args.seed+1,args.teacher_steps)
    vz,vy=generate_pairs(teacher,args.validation_pairs,args.seed+2,args.teacher_steps)
    model=ScalarField(**ckpt['architecture'])
    if args.init=='teacher': model.load_state_dict(teacher.state_dict())
    opt=torch.optim.Adam(model.parameters(),lr=args.lr)
    val=paired_batch(vz,vy,args.validation_size,torch.Generator().manual_seed(args.seed+3),'cpu')
    rng=torch.Generator().manual_seed(args.seed+4)
    initial=evaluate(model,val)
    round_number=int(ckpt.get('reflow_round',0))+1
    settings=dict(preset=ckpt['preset'],mixture=ckpt['mixture'],architecture=ckpt['architecture'],
                  schedule='linear_noise_to_data',path='linear',coupling='teacher_flow',
                  reflow_round=round_number,teacher_checkpoint=str(args.teacher.resolve()),
                  teacher_sha256=hashlib.sha256(args.teacher.read_bytes()).hexdigest(),
                  teacher_schedule=ckpt['schedule'],teacher_training_steps=ckpt['steps'],
                  teacher_steps=args.teacher_steps,teacher_solver='heun',init=args.init,
                  train_pairs=args.train_pairs,validation_pairs=args.validation_pairs,
                  validation_size=args.validation_size,seed=args.seed,steps=args.steps,
                  lr=args.lr,batch_size=args.batch_size,device='cpu',threads=args.threads,
                  time_direction='t: noise 0 -> teacher endpoint 1',
                  torch_version=str(torch.__version__),loss='E[|v((1-t)z+t*teacher(z),t)-(teacher(z)-z)|^2]')
    output.mkdir(parents=True)
    (output/'config.json').write_text(json.dumps(settings,indent=2)+'\n')
    np.savez_compressed(output/'pairs.npz',train_z=z.numpy(),train_y=y.numpy(),validation_z=vz.numpy(),validation_y=vy.numpy())
    print(f'[{ckpt["preset"]}] initial paired validation MSE={initial:.6f}',flush=True)
    with (output/'loss.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['step','train_velocity_mse','val_velocity_mse']);writer.writerow([0,'',initial])
        for step in range(1,args.steps+1):
            model.train();x,t,v=paired_batch(z,y,args.batch_size,rng,'cpu')
            loss=((model(x,t)-v)**2).mean()
            if not torch.isfinite(loss): raise FloatingPointError(f'non-finite loss at {step}')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if step%args.log_every==0 or step==args.steps:
                model.eval();value=evaluate(model,val)
                writer.writerow([step,loss.item(),value]);f.flush()
                print(f'[{ckpt["preset"]}] Reflow {round_number} {step}/{args.steps} val={value:.6f}',flush=True)
    model.eval();final=evaluate(model,val)
    torch.save(dict(format_version=3,model_type='flow_velocity',**settings,
                    velocity_state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}),output/'velocity.pt')
    (output/'summary.json').write_text(json.dumps(dict(initial_velocity_mse=initial,final_velocity_mse=final),indent=2)+'\n')
    print(f'Saved Reflow checkpoint and pairs to {output}',flush=True)


if __name__=='__main__': main()
