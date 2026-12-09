"""Compare teacher/Reflow temporal straightness and few-step Euler generation."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .data import MixtureConfig,sample_target
from .flow import load_flow,simulate_flow
from .sample import empirical_w1


def straightness(paths,times):
    """Deviations in time-position space, not 1D geometric arc length."""
    duration=times[-1]-times[0]
    t=(times-times[0])/duration
    displacement=paths[-1]-paths[0]
    chord=paths[0][None,:]+t[:,None]*displacement[None,:]
    squared=np.mean((paths-chord)**2,axis=1)
    chord_mse=float(np.sum(.5*(squared[:-1]+squared[1:])*np.diff(times))/duration)
    interval_v=np.diff(paths,axis=0)/np.diff(times)[:,None]
    speed_error=np.mean((interval_v-displacement[None,:]/duration)**2,axis=1)
    return dict(chord_mse=chord_mse,velocity_deviation=float(np.sum(speed_error*np.diff(times))/duration))


def plot(output,times,paths,final,target,config,ids,report,show):
    import matplotlib
    if not show: matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(14,11),layout='constrained')
    names=['Teacher FM','Reflow student'];colors=['#3974a5','#be663c']
    endpoints=report['dense']
    lo=min(paths.min(),target.min());hi=max(paths.max(),target.max());pad=max(.1,float(hi-lo)*.04)
    bins=np.linspace(lo-pad,hi+pad,81);grid=np.linspace(bins[0],bins[-1],1000)
    density=sum(w*np.exp(-.5*((grid-m)/s)**2)/(s*np.sqrt(2*np.pi)) for w,m,s in zip(config.weights,config.means,config.stds))
    cmap=plt.get_cmap('viridis')
    for i in [0,1]:
        for j,idx in enumerate(ids): axes[i,0].plot(times,paths[i,:,idx],lw=.85,color=cmap(j/max(1,len(ids)-1)))
        axes[i,0].set(title=f'{names[i]} | chord MSE={endpoints[i]["chord_mse"]:.4g}',xlabel='Generation time t',ylabel='Position x',ylim=(bins[0],bins[-1]))
        axes[i,1].hist(target,bins=bins,density=True,color='#bbc3cc',alpha=.5,label='Target samples')
        axes[i,1].hist(final[i],bins=bins,density=True,histtype='step',color=colors[i],lw=1.6,label=names[i])
        axes[i,1].plot(grid,density,'k--',lw=1,label='Target density')
        axes[i,1].set(title=f'Dense Heun | target W1={endpoints[i]["target_w1"]:.3f}',xlabel='Position x',ylabel='Density')
    axes[0,1].legend(fontsize=8)
    for i in [0,1]:
        rows=[r for r in report['few_step'] if r['model']==names[i]]
        axes[2,0].plot([r['nfe'] for r in rows],[r['mae_to_own_dense'] for r in rows],'-o',color=colors[i],label=names[i])
        one=next(r for r in rows if r['steps']==1)
        axes[2,1].plot([],[],color=colors[i],label=f'{names[i]} | W1={one["target_w1"]:.3f}')
        axes[2,1].hist(report['_one_step'][i],bins=bins,density=True,histtype='step',color=colors[i],lw=1.6)
    axes[2,0].set(xscale='log',xlabel='Euler steps = model evaluations (NFE)',ylabel='Paired MAE to own dense endpoint',title='Discretization error on unseen initial particles')
    axes[2,0].legend(fontsize=8)
    axes[2,1].plot(grid,density,'k--',label='Target density',lw=1)
    axes[2,1].set(title='One-step Euler',xlabel='Position x',ylabel='Density');axes[2,1].legend(fontsize=8)
    for ax in axes.ravel():ax.grid(alpha=.18)
    fig.suptitle(f'{report["preset"]}: Reflow vs teacher | same unseen initial particles | '
                 f'dense Heun {report["reference_steps"]} steps\n'
                 'Reflow learns teacher endpoints; target-distribution improvement is not guaranteed.',fontsize=11)
    fig.savefig(output/'reflow_comparison.png',dpi=160)
    if show:plt.show()
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher',type=Path,required=True)
    parser.add_argument('--reflow',type=Path,required=True)
    parser.add_argument('--particles',type=int,default=4096)
    parser.add_argument('--reference-steps',type=int,default=512)
    parser.add_argument('--step-counts',type=int,nargs='+',default=[1,2,4,8,16,32])
    parser.add_argument('--traces',type=int,default=32)
    parser.add_argument('--seed',type=int,default=31415)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--show',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if min(args.particles,args.reference_steps,args.traces,args.threads,*args.step_counts)<1 or args.traces>args.particles:
        parser.error('positive counts required; traces <= particles')
    if 1 not in args.step_counts: parser.error('include 1 in --step-counts for one-step comparison')
    output=args.output or Path('training-runs/comparisons/reflow')/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if output.exists():parser.error('output already exists')
    torch.set_num_threads(args.threads)
    teacher,tc=load_flow(args.teacher);student,sc=load_flow(args.reflow)
    if sc.get('coupling')!='teacher_flow' or sc.get('teacher_sha256')!=hashlib.sha256(args.teacher.read_bytes()).hexdigest():
        parser.error('reflow checkpoint was not trained from the supplied teacher')
    config=MixtureConfig(**tc['mixture'])
    if MixtureConfig(**sc['mixture'])!=config:parser.error('target mixtures differ')
    z=torch.randn(args.particles,1,generator=torch.Generator().manual_seed(args.seed))
    target,_=sample_target(config,args.particles,torch.Generator().manual_seed(args.seed+1))
    target=target[:,0].numpy();times=np.linspace(0,1,args.reference_steps+1)
    all_ids=torch.arange(args.particles)
    trace_ids=z[:,0].argsort()[torch.linspace(0,args.particles-1,args.traces).round().long()].numpy()
    finals=[];paths=[];dense=[];few=[];one_step=[]
    for i,(name,model) in enumerate(zip(['Teacher FM','Reflow student'],[teacher,student])):
        final,path,_=simulate_flow(model,z,times,all_ids,'heun')
        finals.append(final);paths.append(path)
        dense.append(dict(model=name,target_w1=empirical_w1(final,target),**straightness(path,times)))
        for steps in sorted(set(args.step_counts)):
            f,_,_=simulate_flow(model,z,np.linspace(0,1,steps+1),[],ode_solver='euler')
            few.append(dict(model=name,steps=steps,nfe=steps,target_w1=empirical_w1(f,target),
                            mae_to_own_dense=float(np.abs(f-final).mean()),
                            mae_to_teacher_dense=float(np.abs(f-finals[0]).mean())))
            if steps==1:one_step.append(f)
    report=dict(preset=tc['preset'],mixture=config.to_dict(),seed=args.seed,particles=args.particles,
                reference_steps=args.reference_steps,reference_solver='heun',reference_nfe=2*args.reference_steps,
                teacher=str(args.teacher.resolve()),reflow=str(args.reflow.resolve()),
                teacher_pair_generation_steps=sc['teacher_steps'],reflow_round=sc['reflow_round'],
                dense=dense,few_step=few,
                student_teacher_dense_paired_mae=float(np.abs(finals[1]-finals[0]).mean()),
                notes=['Evaluation source particles are generated independently of the cached training pairs.',
                       'Dense numerical solutions are references, not exact ground truth.',
                       'Chord MSE measures time-parameterized straightness; 1D arc length alone is insufficient.',
                       'Reflow inherits teacher terminal distribution errors.'])
    output.mkdir(parents=True)
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(output/'samples.npz',times=times,initial=z[:,0].numpy(),target=target,
                        trace_indices=trace_ids,trajectories=np.stack(paths)[:,:,trace_ids],
                        final=np.stack(finals),one_step=np.stack(one_step))
    report['_one_step']=one_step
    plot(output,times,np.stack(paths),np.stack(finals),target,config,trace_ids,report,args.show)
    print(json.dumps(dict(dense=dense,one_step=[r for r in few if r['steps']==1]),indent=2))
    print(f'Saved Reflow comparison to {output}',flush=True)


if __name__=='__main__':main()
