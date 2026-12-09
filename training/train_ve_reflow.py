"""Generate frozen conditional VE-FM endpoint pairs and perform one Reflow round."""
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from .conditional import sample_conditions
from .ve_path_flow import load_ve_flow
from .ve_reflow import VEReflowVelocity

@torch.inference_mode()
def generate_pairs(teacher,count,seed,steps,cutoff,device):
    rng=torch.Generator().manual_seed(seed)
    c=sample_conditions(count,teacher.domain,rng)
    z=teacher.schedule.prior_std*torch.randn(count,1,generator=rng)
    ends=[];dt=(1-cutoff)/steps
    for start in range(0,count,2048):
        x=z[start:start+2048].to(device);condition=c[start:start+2048].to(device)
        for i in range(steps):
            u=torch.full_like(x,i*dt);v=teacher(x,u,condition);proposal=x+dt*v
            x=x+.5*dt*(v+teacher(proposal,torch.full_like(x,(i+1)*dt),condition))
        if not torch.isfinite(x).all():raise FloatingPointError('Nonfinite teacher endpoint')
        ends.append(x.cpu());print(f'Teacher pairs: {min(start+2048,count)}/{count}',flush=True)
    return z,torch.cat(ends),c


def batch(pairs,count,rng,device):
    z,y,c=pairs;ids=torch.randint(len(z),(count,),generator=rng);t=torch.rand(count,1,generator=rng)
    return tuple(v.to(device) for v in ((1-t)*z[ids]+t*y[ids],t,c[ids],y[ids]-z[ids]))

@torch.no_grad()
def evaluate(model,example):
    x,t,c,v=example;return float((model.normalized_velocity(x,t,c)-v/model.prior_std).square().mean())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher',type=Path,default=Path('training-runs/ve-path-fm-20000/velocity.pt'))
    p.add_argument('--output',type=Path,default=Path('training-runs/ve-path-reflow-1'))
    p.add_argument('--steps',type=int,default=20000);p.add_argument('--teacher-steps',type=int,default=320)
    p.add_argument('--train-pairs',type=int,default=16384);p.add_argument('--validation-pairs',type=int,default=4096)
    p.add_argument('--seed',type=int,default=2126);p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto')
    a=p.parse_args()
    if a.output.exists():p.error('Existing outputs are never overwritten')
    if min(a.steps,a.teacher_steps,a.train_pairs,a.validation_pairs)<1:p.error('Counts must be positive')
    torch.set_num_threads(1);cuda=torch.cuda.is_available();device=a.device
    if device=='auto':device='cuda' if cuda else 'mps' if torch.backends.mps.is_available() else 'cpu'
    teacher,ck=load_ve_flow(a.teacher,device);teacher.requires_grad_(False)
    digest=hashlib.sha256(a.teacher.read_bytes()).hexdigest();began=time.monotonic()
    print(f'Device={device}; CUDA={cuda}; frozen teacher Heun {a.teacher_steps}',flush=True)
    train=generate_pairs(teacher,a.train_pairs,a.seed+1,a.teacher_steps,ck['time_epsilon'],device)
    validation=generate_pairs(teacher,a.validation_pairs,a.seed+2,a.teacher_steps,ck['time_epsilon'],device)
    a.output.mkdir(parents=True)
    np.savez_compressed(a.output/'pairs.npz',train_z=train[0].numpy(),train_y=train[1].numpy(),train_c=train[2].numpy(),validation_z=validation[0].numpy(),validation_y=validation[1].numpy(),validation_c=validation[2].numpy())
    torch.manual_seed(a.seed);model=VEReflowVelocity(teacher.domain,ck['architecture'],teacher.schedule.prior_std).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.0003)
    val=batch(validation,8192,torch.Generator().manual_seed(a.seed+3),device);rng=torch.Generator().manual_seed(a.seed+4)
    initial=evaluate(model,val)
    settings=dict(format_version=1,model_type='conditional_ve_reflow',reflow_round=1,teacher_checkpoint=str(a.teacher.resolve()),teacher_sha256=digest,teacher_steps=a.teacher_steps,teacher_solver='heun',teacher_time_end=1-ck['time_epsilon'],condition_domain=ck['condition_domain'],architecture=ck['architecture'],prior_std=teacher.schedule.prior_std,steps=a.steps,train_pairs=a.train_pairs,validation_pairs=a.validation_pairs,seed=a.seed,batch_size=512,lr=.0003,device=device,init='fresh',path='x_t=(1-t)*z+t*teacher(z,c)',time_direction='student t=0..1; teacher u=0..0.999',loss='E[|(v_student-(teacher(z,c)-z))/prior_std|^2]',parameterization='v_student=prior_std*normalized_velocity(x/prior_std,t,c)')
    (a.output/'config.json').write_text(json.dumps(settings,indent=2)+'\n')
    print('Teacher pairs ready; initial normalized validation MSE',initial,flush=True)
    with (a.output/'loss.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['step','train_normalized_mse','validation_normalized_mse']);writer.writerow([0,'',initial])
        for step in range(1,a.steps+1):
            x,t,c,target=batch(train,512,rng,device);loss=(model.normalized_velocity(x,t,c)-target/model.prior_std).square().mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite student loss')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if step%2000==0 or step==a.steps:
                value=evaluate(model,val);writer.writerow([step,float(loss.detach()),value]);f.flush()
                print(f'Reflow 1: {step}/{a.steps}, val={value:.7f}, elapsed={time.monotonic()-began:.1f}s',flush=True)
    torch.save(dict(**settings,velocity_state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}),a.output/'velocity.pt')
    summary=dict(initial_normalized_mse=initial,final_normalized_mse=evaluate(model,val),elapsed_seconds=time.monotonic()-began)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    assert hashlib.sha256(a.teacher.read_bytes()).hexdigest()==digest
    print('Saved Reflow 1; teacher unchanged:',summary,flush=True)

if __name__=='__main__':main()
