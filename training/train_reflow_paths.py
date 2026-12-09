"""Train three sequential conditional Reflow rounds for four independent FM teachers."""
import json,math,hashlib,time
from pathlib import Path
import torch
from .conditional import load_conditional,sample_conditions
from .vp_path_flow import load_vp_flow
from .ve_path_flow import load_ve_flow
from .ve_reflow import VEReflowVelocity
from .train_conditional_reflow import batch

@torch.inference_mode()
def endpoints(model,z,c,end,steps=320):
    out=[];dt=end/steps
    for x,condition in zip(z.split(2048),c.split(2048)):
        x=x.clone()
        for i in range(steps):
            t=torch.full_like(x,i*dt);v=model(x,t,condition)
            x=x+dt*.5*(v+model(x+dt*v,torch.full_like(x,(i+1)*dt),condition))
        if not torch.isfinite(x).all():raise RuntimeError('Nonfinite teacher integration')
        out.append(x)
    return torch.cat(out)

def loss(model,data):
    x,t,c,v=data
    return (model.normalized_velocity(x,t,c)-v/model.prior_std).square().mean()

def main():
    torch.set_num_threads(1)
    root=Path('training-runs/reflow-paths-web');root.mkdir(exist_ok=True)
    for family in ['linear','cosine','vp','ve']:
        path=Path(f'training-runs/conditional-baseline/{family}/model.pt') if family in ['linear','cosine'] else Path(f'training-runs/{family}-path-fm-20000/velocity.pt')
        teacher,ck=(load_vp_flow(path) if family=='vp' else load_ve_flow(path) if family=='ve' else load_conditional(path))
        scale=teacher.schedule.prior_std if family in ['vp','ve'] else 1.
        end=1-ck['time_epsilon'] if family in ['vp','ve'] else 1.
        for r in range(1,4):
            output=root/family/f'round-{r}';checkpoint=output/'velocity.pt'
            if checkpoint.exists():
                from .ve_reflow import load_ve_reflow
                teacher,ck=load_ve_reflow(checkpoint);path=checkpoint;end=1.;continue
            output.mkdir(parents=True,exist_ok=True);start=time.monotonic();seed=20261210+r*10
            rng=torch.Generator().manual_seed(seed)
            c=sample_conditions(73728,teacher.domain,rng);z=scale*torch.randn(len(c),1,generator=rng)
            y=endpoints(teacher,z,c,end)
            refined=endpoints(teacher,z[-512:],c[-512:],end,640)
            mae=(refined-y[-512:]).abs().mean().item()
            if mae>.01:raise RuntimeError(f'Integration error {mae}')
            train=(z[:65536],y[:65536],c[:65536]);valpairs=(z[65536:],y[65536:],c[65536:])
            torch.manual_seed(seed);model=VEReflowVelocity(teacher.domain,teacher.architecture,scale)
            opt=torch.optim.Adam(model.parameters(),lr=.0003);val=batch(valpairs,8192,rng,'cpu');initial=loss(model,val).item()
            print(f'{family} round {r}: pairs ready, integration MAE {mae:.6g}',flush=True)
            history=[]
            for step in range(1,20001):
                for group in opt.param_groups:group['lr']=.0003*(.1+.9*.5*(1+math.cos(math.pi*(step-1)/20000)))
                value=loss(model,batch(train,512,rng,'cpu'))
                if not torch.isfinite(value):raise RuntimeError('Nonfinite loss')
                opt.zero_grad(set_to_none=True);value.backward();opt.step()
                if step%5000==0:
                    v=loss(model,val).item();history.append([step,v]);print(f'{family} round {r}: {step} val {v:.7f}',flush=True)
            settings=dict(format_version=1,model_type='conditional_ve_reflow',source_family=family,reflow_round=r,prior_std=scale,condition_domain=teacher.domain.to_dict(),architecture=teacher.architecture,steps=20000,teacher_checkpoint=str(path),teacher_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),teacher_time_end=end,teacher_steps=320,teacher_integration_mae=mae,train_pairs=65536,validation_pairs=8192,seed=seed,loss='normalized paired linear velocity MSE',initial_normalized_mse=initial,final_normalized_mse=loss(model,val).item(),history=history,seconds=time.monotonic()-start)
            torch.save(dict(**settings,velocity_state_dict=model.state_dict()),checkpoint)
            (output/'summary.json').write_text(json.dumps(settings,indent=2)+'\n')
            teacher=model.eval();path=checkpoint;end=1.
            print(f'Saved {checkpoint}',flush=True)
if __name__=='__main__':main()
