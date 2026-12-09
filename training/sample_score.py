"""Compare VP/VE SDE/ODE and optional independent Flow Matching ODE."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import torch
from .data import MixtureConfig,sample_target
from .diffusion import load_score
from .sample import empirical_w1
from .flow import load_flow,simulate_flow


@torch.inference_mode()
def simulate_score(model,initial,times,trace_indices,noise_seed=27182,ode_solver='heun',snapshot_indices=None):
    if ode_solver not in ('euler','heun'):
        raise ValueError('unknown ODE solver')
    if initial.device.type!='cpu' or initial.ndim!=2 or initial.shape[1]!=1:
        raise ValueError('expected CPU initial tensor [N,1]')
    times=np.asarray(times)
    if times.ndim!=1 or len(times)<2 or not np.all(np.isfinite(times)) or not np.all(np.diff(times)>0) or times[0]<0 or times[-1]>=1:
        raise ValueError('generation times must increase in [0,1)')
    states=[initial.clone(),initial.clone()]
    paths=np.empty((2,len(times),len(trace_indices)),dtype=np.float32)
    paths[:,0]=initial[trace_indices,0].numpy()[None,:]
    snapshot_indices=[] if snapshot_indices is None else list(snapshot_indices)
    snapshots=np.empty((2,len(snapshot_indices),initial.shape[0]),dtype=np.float32)
    snapshot_slots={step:j for j,step in enumerate(snapshot_indices)}
    if 0 in snapshot_slots:
        snapshots[:,snapshot_slots[0]]=initial[:,0].numpy()[None,:]
    rng=torch.Generator().manual_seed(noise_seed)
    def field(x,u,factor):
        tau=torch.full_like(x,float(1-u))
        f,g2=model.schedule.coefficients(x,tau)
        return -f+factor*g2*model(x,tau),g2
    for i,(u,next_u) in enumerate(zip(times[:-1],times[1:]),1):
        dt=float(next_u-u)
        drift,g2=field(states[0],u,1.)
        states[0]=states[0]+dt*drift+(g2*dt).sqrt()*torch.randn(initial.shape,generator=rng)
        x=states[1]; v,_=field(x,u,.5); proposal=x+dt*v
        states[1]=proposal if ode_solver=='euler' else x+.5*dt*(v+field(proposal,next_u,.5)[0])
        for k,x in enumerate(states):
            if not torch.isfinite(x).all():
                raise FloatingPointError(f'non-finite sample at generation time {next_u}; nothing clipped')
            paths[k,i]=x[trace_indices,0].numpy()
            if i in snapshot_slots:
                snapshots[k,snapshot_slots[i]]=x[:,0].numpy()
    result=(np.stack([x[:,0].numpy() for x in states]),paths)
    return (*result,snapshots) if snapshot_indices else result


def plot_comparison(output,times,paths,final,initials,target,ids,labels,metrics,config,settings,show,early_times=None,early_samples=None):
    import matplotlib
    if not show: matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    n=len(labels)
    fig=plt.figure(figsize=(14,3*n+sum(label.startswith('VE') for label in labels)),layout='constrained')
    heights=[h for label in labels for h in ([1,3] if label.startswith('VE') else [3])]
    layout=fig.add_gridspec(len(heights),2,height_ratios=heights)
    row=0
    axes=[]
    for i,label in enumerate(labels):
        if label.startswith('VE'):
            early_ax=fig.add_subplot(layout[row,0])
            ax=fig.add_subplot(layout[row+1,0])
            pair=early_samples[(i//2)*2:(i//2)*2+2]
            early_bins=np.linspace(pair.min(),pair.max(),settings['bins']+1)
            for j,u in enumerate(early_times):
                early_ax.hist(early_samples[i,j],bins=early_bins,density=True,histtype='step',
                              lw=1,label=f'u={u:.3f}')
            early_ax.set_title('Early sample distributions (u=0 to 0.2)',fontsize=9)
            early_ax.set_xlabel('Position x',fontsize=8,labelpad=0)
            early_ax.set_ylabel('Density',fontsize=8)
            early_ax.tick_params(labelsize=7,pad=1)
            early_ax.legend(loc='upper right',fontsize=7,ncol=4,framealpha=.7)
            early_ax.grid(alpha=.15)
        else:
            ax=fig.add_subplot(layout[row,0])
        span=2 if label.startswith('VE') else 1
        axes.append((ax,fig.add_subplot(layout[row:row+span,1])))
        row+=span
    hist_values=np.concatenate([final.ravel(),target])
    low,high=hist_values.min(),hist_values.max(); margin=max(.1,float(high-low)*.04)
    low-=margin; high+=margin
    bins=np.linspace(low,high,settings['bins']+1); grid=np.linspace(low,high,1200)
    density=sum(w*np.exp(-.5*((grid-m)/s)**2)/(s*np.sqrt(2*np.pi)) for w,m,s in zip(config.weights,config.means,config.stds))
    cmap=plt.get_cmap('viridis')
    # Same IDs and colors across all rows; actual positions have different VP/VE scales.
    z=initials[0]/settings['prior_stds'][0]
    norm=Normalize(float(z[ids].min()),float(z[ids].max())+1e-9)
    for i,label in enumerate(labels):
        ax,hist=axes[i]
        visible=times>=.2 if label.startswith('VE') else np.ones(len(times),dtype=bool)
        for j,idx in enumerate(ids): ax.plot(times[visible],paths[i,visible,j],color=cmap(norm(z[idx])),lw=.8,alpha=.8)
        pair=paths[(i//2)*2:(i//2)*2+2][:,visible,:]
        a,b=pair.min(),pair.max(); pad=max(.1,float(b-a)*.04)
        ax.set(title=label+(' | u >= 0.2' if label.startswith('VE') else ''),ylabel='Position x',xlabel='Generation time t = u' if label.startswith('Flow') else 'Generation time u = 1 - tau',ylim=(a-pad,b+pad),xlim=(.2 if label.startswith('VE') else times[0],times[-1]))
        ax.grid(alpha=.18)
        hist.hist(target,bins=bins,density=True,color='#bdc5cf',alpha=.5,label='Target samples')
        hist.hist(final[i],bins=bins,density=True,histtype='step',lw=1.7,
                  color=('#bc6638' if 'Reflow' in label else ('#33846f' if '(Linear)' in label else '#7952a4')) if label.startswith('Flow') else ['#b94e46','#3c70aa'][i%2],label='Generated samples')
        hist.plot(grid,density,'k--',lw=1.1,label='Target density')
        hist.set(title=f'Final histogram | empirical W1={metrics[label]["target_w1"]:.3f}',
                 xlabel='Position x',ylabel='Density',xlim=(low,high))
        hist.grid(alpha=.18)
        if i==0: hist.legend(fontsize=8)
    ymax=max(ax.get_ylim()[1] for ax in [pair[1] for pair in axes])
    for ax in [pair[1] for pair in axes]: ax.set_ylim(0,ymax)
    fig.suptitle(f'{settings["preset"]} | N={len(target)}, steps={settings["steps"]}, ODE={settings["ode_solver"]}\n'
                 f'Gaussian initialization; stop at generation time {times[-1]:g}. '
                 'VE main view: u >= 0.2; early sample distributions above. No analytical intermediate density.',fontsize=11)
    fig.savefig(output/'comparison.png',dpi=160)
    if show: plt.show()
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,nargs='+',default=[])
    parser.add_argument('--flow-checkpoint',type=Path,nargs='+',default=[])
    parser.add_argument('--particles',type=int,default=4096)
    parser.add_argument('--steps',type=int,default=1000)
    parser.add_argument('--traces',type=int,default=32)
    parser.add_argument('--bins',type=int,default=80)
    parser.add_argument('--seed',type=int,default=31415)
    parser.add_argument('--noise-seed',type=int,default=27182)
    parser.add_argument('--time-epsilon',type=float) # use checkpoint training cutoff by default
    parser.add_argument('--ode-solver',choices=['euler','heun'],default='heun')
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--show',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if min(args.particles,args.steps,args.traces,args.bins,args.threads)<1 or args.traces>args.particles:
        parser.error('counts must be positive; traces <= particles')
    output=args.output or Path('training-runs')/'comparisons'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if output.exists(): parser.error('output already exists')
    torch.set_num_threads(args.threads)
    loaded=[load_score(p) for p in args.checkpoint]
    flow_loaded=[load_flow(p) for p in args.flow_checkpoint]
    if not loaded and not flow_loaded:
        parser.error('provide --checkpoint and/or --flow-checkpoint')
    reference=loaded[0][1] if loaded else flow_loaded[0][1]
    config=MixtureConfig(**reference['mixture'])
    if any(MixtureConfig(**c['mixture'])!=config for _,c in flow_loaded):
        parser.error('Flow Matching and score checkpoints must share a target mixture')
    if any(MixtureConfig(**c['mixture'])!=config for _,c in loaded): parser.error('checkpoints must share a target mixture')
    flow_paths=[c['schedule'] for _,c in flow_loaded]
    flow_ids=[(c['schedule'],c.get('reflow_round',0)) for _,c in flow_loaded]
    if len(set(flow_ids))!=len(flow_ids):
        parser.error('provide at most one FM checkpoint per path and reflow round')
    cutoff=max((c['time_epsilon'] for _,c in loaded),default=0.)
    epsilon=cutoff if args.time_epsilon is None else args.time_epsilon
    if not cutoff<=epsilon<1: parser.error('require training cutoff <= time-epsilon < 1')
    kinds=[m.schedule.kind for m,_ in loaded]
    if 've' in kinds and 1-epsilon<=.2:
        parser.error('VE zoom requires generation to continue beyond u=0.2')
    if len(set(kinds))!=len(kinds): parser.error('provide at most one checkpoint per VP/VE schedule')
    z=torch.randn(args.particles,1,generator=torch.Generator().manual_seed(args.seed))
    ids=z[:,0].argsort()[torch.linspace(0,args.particles-1,args.traces).round().long()]
    target,_=sample_target(config,args.particles,torch.Generator().manual_seed(args.seed+1))
    target2,_=sample_target(config,args.particles,torch.Generator().manual_seed(args.seed+2))
    target=target[:,0].numpy(); times=np.linspace(0,1-epsilon,args.steps+1)
    early_indices=np.unique([np.abs(times-u).argmin() for u in [0,.05,.1,.2]])
    early_times=times[early_indices]
    finals=[]; trajectories=[]; initials=[]; labels=[]; scales=[]; early=[]
    for model,ckpt in loaded:
        initial=z*model.schedule.prior_std
        f,p,e=simulate_score(model,initial,times,ids,args.noise_seed,args.ode_solver,early_indices)
        finals.extend(f); trajectories.extend(p); early.extend(e)
        initials.extend([initial[:,0].numpy()]*2); scales.extend([model.schedule.prior_std]*2)
        labels.extend([f'{model.schedule.kind.upper()} Reverse SDE',f'{model.schedule.kind.upper()} PF ODE'])
    for model,flow_ckpt in flow_loaded:
        f,p,e=simulate_flow(model,z,times,ids,args.ode_solver,early_indices)
        finals.append(f); trajectories.append(p); early.append(e)
        initials.append(z[:,0].numpy()); scales.append(1.)
        path_name='Linear' if flow_ckpt['schedule']=='linear_noise_to_data' else 'Cosine/Sine'
        round_number=flow_ckpt.get('reflow_round',0)
        suffix=f', Reflow {round_number}' if round_number else ''
        labels.append(f'Flow Matching ({path_name}{suffix}) ODE')
    final=np.stack(finals); paths=np.stack(trajectories); initials=np.stack(initials)
    metrics={label:dict(target_w1=empirical_w1(final[i],target),mean=float(final[i].mean()),std=float(final[i].std())) for i,label in enumerate(labels)}
    settings=dict(preset=reference['preset'],checkpoints=[str(p.resolve()) for p in args.checkpoint],
                  diffusions=[m.schedule.to_dict() for m,_ in loaded],
                  training_steps=[c['steps'] for _,c in loaded],prior_stds=scales,
                  mixture=config.to_dict(),particles=args.particles,steps=args.steps,bins=args.bins,
                  traces=args.traces,seed=args.seed,noise_seed=args.noise_seed,
                  time_epsilon=epsilon,grid='uniform generation time',ode_solver=args.ode_solver,
                  sde_solver='euler_maruyama',device='cpu',threads=args.threads,
                  ve_zoom_start=.2,early_snapshot_times=early_times.tolist(),
                  flow_checkpoints=[str(p.resolve()) for p in args.flow_checkpoint],
                  flow_schedules=flow_paths,
                  flow_reflow_rounds=[c.get('reflow_round',0) for _,c in flow_loaded],
                  flow_training_steps=[c['steps'] for _,c in flow_loaded])
    report=dict(settings=settings,metrics=metrics,
                target_sample_baseline_w1=empirical_w1(target,target2.numpy()),
                notes=['Same score and initial particles within each SDE/ODE pair.',
                       'VP and VE share standardized Gaussian draws, not physical initial scale.',
                       'VP/VE and independent FM paths need not share intermediate distributions or velocities.',
                       'Finite terminal prior and positive final tau introduce approximation.',
                       'Learned score and finite steps need not give exactly matching marginals.'])
    output.mkdir(parents=True)
    np.savez_compressed(output/'samples.npz',times=times,forward_times=1-times,initial=initials,
                        target=target,trace_indices=ids.numpy(),trajectories=paths,final=final,methods=np.array(labels),
                        early_times=early_times,early_samples=np.stack(early))
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    plot_comparison(output,times,paths,final,initials,target,ids.numpy(),labels,metrics,config,settings,args.show,early_times,np.stack(early))
    print(json.dumps(metrics,indent=2)); print(f'Saved local comparison to {output}',flush=True)


if __name__=='__main__': main()
