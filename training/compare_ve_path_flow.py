"""Compare VE score PF ODE and independent VE-path FM using matched sampling."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from .conditional import load_conditional,canonical_condition,mixture_from_condition,training_batch
from .ve_path_flow import load_ve_flow
from .flow import simulate_flow
from .sample_score import plot_comparison
from .sample import empirical_w1
from .data import PRESETS,sample_target

class ScorePF:
    def __init__(self,model,c):self.model=model;self.c=c
    def __call__(self,x,u):
        tau=1-u;_,g2=self.model.schedule.coefficients(x,tau)
        return .5*g2*self.model(x,tau,self.c)

class FlowField:
    def __init__(self,model,c):self.model=model;self.c=c
    def __call__(self,x,u):return self.model(x,u,self.c)

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--score',type=Path,default=Path('training-runs/conditional-baseline/ve/model.pt'))
    p.add_argument('--flow',type=Path,default=Path('training-runs/ve-path-fm-20000/velocity.pt'))
    p.add_argument('--output',type=Path,default=Path('training-runs/ve-path-fm-comparison'))
    p.add_argument('--particles',type=int,default=2048);p.add_argument('--steps',type=int,default=320)
    p.add_argument('--seed',type=int,default=31415)
    a=p.parse_args()
    if a.output.exists():p.error('Output exists; previous results are preserved')
    if min(a.steps,a.particles)<32:p.error('At least 32 particles and steps required')
    torch.set_num_threads(1)
    score,sc=load_conditional(a.score);flow,fc=load_ve_flow(a.flow)
    assert sc['kind']=='ve' and sc['diffusion']==fc['diffusion'] and sc['condition_domain']==fc['condition_domain']
    epsilon=max(sc['time_epsilon'],fc['time_epsilon']);times=np.linspace(0,1-epsilon,a.steps+1)
    indices=np.unique([np.abs(times-u).argmin() for u in [0,.05,.1,.2]])
    z=torch.randn(a.particles,1,generator=torch.Generator().manual_seed(a.seed));initial=z*score.schedule.prior_std
    ids=z[:,0].argsort()[torch.linspace(0,a.particles-1,32).round().long()]
    cases={k:canonical_condition(c.means,[v*v for v in c.stds],c.weights) for k,c in PRESETS.items()}
    cases['custom']=canonical_condition([-2.2,2.7],[.16,.81],[.65,.35])
    a.output.mkdir(parents=True)
    reports={}
    for case,c in cases.items():
        assert score.domain.contains(c) and flow.domain.contains(c)
        config=mixture_from_condition(c);target,_=sample_target(config,a.particles,torch.Generator().manual_seed(a.seed+1))
        target2,_=sample_target(config,a.particles,torch.Generator().manual_seed(a.seed+2))
        fields=[ScorePF(score,c),FlowField(flow,c)];labels=['VE score PF ODE','VE path FM ODE'];final=[];paths=[];early=[]
        print('Sampling',case,flush=True)
        for field in fields:
            f,t,e=simulate_flow(field,initial,times,ids,'heun',indices);final.append(f);paths.append(t);early.append(e)
        final=np.stack(final);paths=np.stack(paths);early=np.stack(early);target=target[:,0].numpy()
        metrics={label:dict(target_w1=empirical_w1(final[i],target),mean=float(final[i].mean()),std=float(final[i].std())) for i,label in enumerate(labels)}
        settings=dict(preset=f'VE-path comparison / {case}',particles=a.particles,steps=a.steps,bins=80,traces=32,prior_stds=[score.schedule.prior_std]*2,ode_solver='heun',time_epsilon=epsilon,seed=a.seed,mixture=config.to_dict(),score_training_steps=sc['steps'],flow_training_steps=fc['steps'],diffusion=sc['diffusion'])
        report=dict(settings=settings,metrics=metrics,between_methods_w1=empirical_w1(final[0],final[1]),paired_endpoint_rmse=float(np.sqrt(np.mean((final[0]-final[1])**2))),target_sample_baseline_w1=empirical_w1(target,target2[:,0].numpy()),notes=['Both methods use identical physical initial particles, same condition, VE schedule, time grid and Heun solver.','Gaussian initialization is a shared approximation to the exact terminal noised-data mixture.','FM learns a schedule-normalized conditional velocity; weighted loss is related to VE noise regression.','Matching ideal fields does not imply identical learned fields after finite training.'])
        out=a.output/case;out.mkdir()
        np.savez_compressed(out/'samples.npz',times=times,initial=initial.numpy(),target=target,final=final,trajectories=paths,trace_indices=ids.numpy(),condition=c.numpy(),early_times=times[indices],early_samples=early,methods=np.array(labels))
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        plot_comparison(out,times,paths,final,np.repeat(initial[:,0].numpy()[None],2,axis=0),target,ids.numpy(),labels,metrics,config,settings,False,times[indices],early)
        reports[case]=report;print(json.dumps(dict(case=case,metrics=metrics,between_methods_w1=report['between_methods_w1'])),flush=True)
    # Same fresh held-out noisy examples for both learned fields.
    x,tau,c,noise=training_batch('ve',16384,score.domain,torch.Generator().manual_seed(20261209),epsilon,'cpu',score.schedule)
    u=1-tau;normalized=flow.normalized_velocity(x,u,c);eps_pred=score.raw(x,tau,c)
    diagnostics=dict(score_noise_mse=float((eps_pred-noise).square().mean()),flow_normalized_velocity_mse=float((normalized+noise).square().mean()),normalized_field_disagreement_mse=float((normalized+eps_pred).square().mean()))
    summary=dict(cases=reports,heldout=diagnostics,score_sha256=hashlib.sha256(a.score.read_bytes()).hexdigest(),flow_sha256=hashlib.sha256(a.flow.read_bytes()).hexdigest())
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('Held-out:',diagnostics,flush=True)

if __name__=='__main__':main()
