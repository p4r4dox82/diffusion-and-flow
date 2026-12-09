"""Train an independent VP-path FM model with matched score-model settings."""
import argparse,csv,hashlib,json,time
from pathlib import Path
import torch
from .conditional import load_conditional
from .vp_path_flow import VPPathVelocity,velocity_batch

@torch.no_grad()
def evaluate(model,batch):
    x,u,c,target=batch
    return float((model.normalized_velocity(x,u,c)-target).square().mean())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=Path('training-runs/conditional-baseline/vp/model.pt'))
    p.add_argument('--output',type=Path,default=Path('training-runs/vp-path-fm-20000'))
    p.add_argument('--steps',type=int,help='Default: match reference updates')
    p.add_argument('--device',choices=['cpu','mps','cuda','auto'],default='auto')
    a=p.parse_args()
    if a.output.exists():p.error('Existing results are never overwritten')
    reference,ck=load_conditional(a.reference)
    if ck['kind']!='vp':p.error('Reference must be VP score')
    torch.set_num_threads(ck['threads']);cuda=torch.cuda.is_available()
    device=a.device if a.device!='auto' else ('cuda' if cuda else 'mps' if torch.backends.mps.is_available() else 'cpu')
    steps=a.steps or ck['steps']
    if steps<1:p.error('steps must be positive')
    torch.manual_seed(ck['seed']);began=time.monotonic()
    model=VPPathVelocity(reference.domain,ck['architecture'],ck['diffusion']).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=ck['lr'])
    rng=torch.Generator().manual_seed(ck['seed']+1)
    val=velocity_batch(ck['validation_size'],model.domain,torch.Generator().manual_seed(ck['seed']+2),ck['time_epsilon'],device,model.schedule)
    initial=evaluate(model,val);a.output.mkdir(parents=True)
    settings=dict(format_version=1,model_type='conditional_vp_path_velocity',condition_domain=ck['condition_domain'],architecture=ck['architecture'],diffusion=ck['diffusion'],steps=steps,batch_size=ck['batch_size'],lr=ck['lr'],seed=ck['seed'],time_epsilon=ck['time_epsilon'],device=device,threads=ck['threads'],reference=str(a.reference.resolve()),reference_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),path='x_u = alpha(1-u)*y + sigma(1-u)*epsilon',target='beta*x_u/2 - beta*epsilon/(2*sigma)',loss='MSE of velocity residual divided by beta/(2*sigma); equivalent to time-weighted physical velocity MSE',parameterization='v = beta*x/2 + beta/(2*sigma) * normalized_velocity(x,u,c)',initialization='random; no score-model weights, score targets or teacher trajectories used')
    (a.output/'config.json').write_text(json.dumps(settings,indent=2)+'\n')
    print(f'Device={device}; CUDA={cuda}; steps={steps}; initial normalized velocity MSE={initial:.6f}',flush=True)
    with (a.output/'loss.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['step','train_normalized_velocity_mse','validation_normalized_velocity_mse']);writer.writerow([0,'',initial])
        for step in range(1,steps+1):
            x,u,c,target=velocity_batch(ck['batch_size'],model.domain,rng,ck['time_epsilon'],device,model.schedule)
            loss=(model.normalized_velocity(x,u,c)-target).square().mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if step%1000==0 or step==steps:
                value=evaluate(model,val);writer.writerow([step,float(loss.detach()),value]);f.flush()
                print(f'{step}/{steps} validation={value:.6f}, elapsed={time.monotonic()-began:.1f}s',flush=True)
    final=evaluate(model,val)
    torch.save(dict(**settings,velocity_state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}),a.output/'velocity.pt')
    (a.output/'summary.json').write_text(json.dumps(dict(initial_normalized_mse=initial,final_normalized_mse=final,elapsed_seconds=time.monotonic()-began),indent=2)+'\n')
    assert hashlib.sha256(a.reference.read_bytes()).hexdigest()==settings['reference_sha256']
    print('Saved',a.output/'velocity.pt',flush=True)

if __name__=='__main__':main()
