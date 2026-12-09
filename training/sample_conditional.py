"""Generate a chosen two-Gaussian target from the same conditional checkpoints."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import warnings
import numpy as np
import torch
from .conditional import canonical_condition,mixture_from_condition,load_conditional,BoundConditional
from .data import PRESETS,sample_target
from .sample import empirical_w1
from .sample_score import simulate_score,plot_comparison
from .flow import simulate_flow


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir',type=Path,required=True)
    parser.add_argument('--models',nargs='+',choices=['vp','ve','linear','cosine'],default=['vp','ve','linear','cosine'])
    parser.add_argument('--preset',choices=list(PRESETS),default='separated')
    parser.add_argument('--means',nargs=2,type=float)
    parser.add_argument('--variances',nargs=2,type=float)
    parser.add_argument('--weights',nargs=2,type=float)
    parser.add_argument('--allow-extrapolation',action='store_true')
    parser.add_argument('--particles',type=int,default=4096)
    parser.add_argument('--steps',type=int,default=1000)
    parser.add_argument('--traces',type=int,default=32)
    parser.add_argument('--bins',type=int,default=80)
    parser.add_argument('--seed',type=int,default=31415)
    parser.add_argument('--noise-seed',type=int,default=27182)
    parser.add_argument('--time-epsilon',type=float)
    parser.add_argument('--ode-solver',choices=['heun','euler'],default='heun')
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--show',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if len(set(args.models))!=len(args.models):parser.error('duplicate model kind')
    if min(args.particles,args.steps,args.traces,args.bins,args.threads)<1 or args.traces>args.particles:parser.error('invalid counts')
    custom=[args.means,args.variances,args.weights]
    try:
        if any(a is not None for a in custom):
            if not all(a is not None for a in custom):raise ValueError('custom targets require --means, --variances and --weights together')
            condition=canonical_condition(*custom);case='custom'
        else:
            config=PRESETS[args.preset]
            condition=canonical_condition(config.means,[v*v for v in config.stds],config.weights);case=args.preset
    except ValueError as e:parser.error(str(e))
    config=mixture_from_condition(condition)
    torch.set_num_threads(args.threads)
    loaded=[]
    for kind in ['vp','ve','linear','cosine']:
        if kind in args.models:
            path=args.checkpoint_dir/kind/'model.pt'
            model,ckpt=load_conditional(path)
            if ckpt['kind']!=kind:parser.error('checkpoint kind does not match directory')
            inside=model.domain.contains(condition)
            if not inside and not args.allow_extrapolation:parser.error(f'target outside {kind} training domain; --allow-extrapolation explicitly opts into unvalidated extrapolation')
            if not inside:warnings.warn(f'{kind}: extrapolation outside training domain',stacklevel=1)
            loaded.append((kind,model,ckpt,path,inside))
    cutoff=max((c['time_epsilon'] for _,_,c,_,_ in loaded),default=0.)
    epsilon=cutoff if args.time_epsilon is None else args.time_epsilon
    if not cutoff<=epsilon<1:parser.error('cutoff must be within trained time range')
    if 've' in args.models and 1-epsilon<=.2:parser.error('VE zoom requires generation beyond u=0.2')
    output=args.output or Path('training-runs/conditional-comparisons')/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if output.exists():parser.error('output exists; choose another directory')
    z=torch.randn(args.particles,1,generator=torch.Generator().manual_seed(args.seed))
    ids=z[:,0].argsort()[torch.linspace(0,args.particles-1,args.traces).round().long()]
    target,_=sample_target(config,args.particles,torch.Generator().manual_seed(args.seed+1))
    target2,_=sample_target(config,args.particles,torch.Generator().manual_seed(args.seed+2))
    target=target[:,0].numpy();times=np.linspace(0,1-epsilon,args.steps+1)
    early_indices=np.unique([np.abs(times-u).argmin() for u in [0,.05,.1,.2]])
    early_times=times[early_indices]
    finals=[];trajectories=[];initials=[];labels=[];scales=[];early=[]
    for kind,model,ckpt,path,inside in loaded:
        bound=BoundConditional(model,condition)
        if kind in ('vp','ve'):
            initial=z*model.schedule.prior_std
            f,p,e=simulate_score(bound,initial,times,ids,args.noise_seed,args.ode_solver,early_indices)
            finals.extend(f);trajectories.extend(p);early.extend(e)
            initials.extend([initial[:,0].numpy()]*2);scales.extend([model.schedule.prior_std]*2)
            labels.extend([f'{kind.upper()} Conditional Reverse SDE',f'{kind.upper()} Conditional PF ODE'])
        else:
            f,p,e=simulate_flow(bound,z,times,ids,args.ode_solver,early_indices)
            finals.append(f);trajectories.append(p);early.append(e)
            initials.append(z[:,0].numpy());scales.append(1.)
            labels.append(f'Flow Matching Conditional ({"Linear" if kind=="linear" else "Cosine/Sine"}) ODE')
    final=np.stack(finals);paths=np.stack(trajectories);initials=np.stack(initials)
    metrics={label:dict(target_w1=empirical_w1(final[i],target),mean=float(final[i].mean()),std=float(final[i].std())) for i,label in enumerate(labels)}
    settings=dict(preset=f'conditional {case}',mixture=config.to_dict(),condition=condition[0].tolist(),
                  condition_variances=condition[0,2:4].tolist(),condition_weight_1=condition[0,4].item(),
                  checkpoints=[str(path.resolve()) for _,_,_,path,_ in loaded],
                  within_training_domain=all(inside for _,_,_,_,inside in loaded),
                  training_domains={kind:c['condition_domain'] for kind,_,c,_,_ in loaded},
                  training_steps={kind:c['steps'] for kind,_,c,_,_ in loaded},
                  particles=args.particles,steps=args.steps,traces=args.traces,bins=args.bins,
                  seed=args.seed,noise_seed=args.noise_seed,time_epsilon=epsilon,
                  prior_stds=scales,ode_solver=args.ode_solver,sde_solver='euler_maruyama',
                  device='cpu',threads=args.threads,ve_zoom_start=.2)
    report=dict(settings=settings,metrics=metrics,target_sample_baseline_w1=empirical_w1(target,target2.numpy()),
                notes=['A fixed condition is supplied to the same model throughout each trajectory.',
                       'Variances are CLI inputs; target sampling uses their square roots.',
                       'New combinations within the domain are not guaranteed exact.',
                       'VP/VE terminal prior and endpoint truncation approximations remain.',
                       'Conditional Reflow is not part of this run.'])
    output.mkdir(parents=True)
    np.savez_compressed(output/'samples.npz',times=times,forward_times=1-times,initial=initials,
                        condition=condition.numpy(),target=target,trace_indices=ids.numpy(),
                        trajectories=paths,final=final,methods=np.array(labels),
                        early_times=early_times,early_samples=np.stack(early))
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    plot_comparison(output,times,paths,final,initials,target,ids.numpy(),labels,metrics,config,settings,args.show,early_times,np.stack(early))
    print(json.dumps(dict(condition=condition[0].tolist(),metrics=metrics),indent=2))
    print(f'Saved conditional comparison to {output}',flush=True)


if __name__=='__main__':main()
