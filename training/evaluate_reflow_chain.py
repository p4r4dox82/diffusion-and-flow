"""Compare a conditional cosine teacher and its uploaded/extended Reflow chain."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from .conditional import load_conditional, canonical_condition, mixture_from_condition
from .data import sample_target
from .evaluate_reflow import straightness
from .flow import simulate_flow
from .sample import empirical_w1
from .ve_reflow import load_ve_reflow


class FixedCondition:
    def __init__(self,model,c): self.model,self.c=model,c
    def __call__(self,x,t): return self.model(x,t,self.c)


def plot(out,times,paths,finals,singles,target,config,rows,few,selected,filename):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(selected),3,figsize=(17,3*len(selected)),layout='constrained')
    lo=min(target.min(),finals.min(),singles.min())-.3
    hi=max(target.max(),finals.max(),singles.max())+.3
    bins=np.linspace(lo,hi,100);grid=np.linspace(lo,hi,1200)
    density=sum(w*np.exp(-.5*((grid-m)/s)**2)/(s*np.sqrt(2*np.pi)) for w,m,s in zip(config.weights,config.means,config.stds))
    ymax=1.08*max(float(density.max()),*(float(np.histogram(a,bins=bins,density=True)[0].max()) for a in [*finals,*singles]))
    for row,i in enumerate(selected):
        name='Cosine FM teacher' if i==0 else f'Reflow {i}'
        for j in range(paths.shape[2]): axes[row,0].plot(times,paths[i,:,j],lw=.8,color=plt.cm.viridis(j/(paths.shape[2]-1)))
        axes[row,0].set(title=f'{name} | chord MSE {rows[i]["chord_mse"]:.3g}',xlabel='Natural generation time',ylabel='Position',ylim=(lo,hi))
        one=next(r for r in few if r['round']==i and r['steps']==1)
        for col,data,w1,title in [(1,finals[i],rows[i]['target_w1'],'Dense Heun 320'),(2,singles[i],one['target_w1'],'One-step Euler')]:
            axes[row,col].hist(target,bins=bins,density=True,color='#cbd5e1',alpha=.5,label='Target samples')
            axes[row,col].hist(data,bins=bins,density=True,histtype='step',lw=1.5,color=plt.cm.turbo(i/10),label=name)
            axes[row,col].plot(grid,density,'k--',lw=1,label='Target density')
            axes[row,col].set(title=f'{title} | W1 {w1:.4f}',xlabel='Position',ylabel='Density',ylim=(0,ymax))
        axes[row,1].legend(fontsize=7)
    for ax in axes.ravel(): ax.grid(alpha=.15)
    fig.suptitle('Conditional cosine teacher -> sequential linear-endpoint Reflow | identical unseen particles\n'
                 f'means {tuple(round(m,2) for m in config.means)}, variances {tuple(round(s*s,2) for s in config.stds)}, weights {tuple(round(w,2) for w in config.weights)}',fontsize=11)
    fig.savefig(out/filename,dpi=145);plt.close(fig)


def metrics_plot(out,dense,few):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(16,4.5),layout='constrained')
    rounds=[r['round'] for r in dense]
    axes[0].plot(rounds,[r['chord_mse'] for r in dense],'-o')
    axes[0].set(yscale='log',xlabel='Reflow round (0 = teacher)',ylabel='Chord MSE',title='Temporal straightness',xticks=rounds)
    one=[r for r in few if r['steps']==1]
    axes[1].plot(rounds,[r['mae_to_own_dense'] for r in one],'-o',label='One-step MAE to own dense')
    axes[1].plot(rounds,[r['mae_to_original_teacher_dense'] for r in one],'-o',label='One-step MAE to original teacher')
    axes[1].set(yscale='log',xlabel='Reflow round',ylabel='Paired endpoint MAE',title='One-step endpoint error',xticks=rounds)
    axes[2].plot(rounds,[r['target_w1'] for r in dense],'-o',label='Dense target W1')
    axes[2].plot(rounds,[r['target_w1'] for r in one],'-o',label='One-step target W1')
    axes[2].set(xlabel='Reflow round',ylabel='Empirical target W1',title='Distribution accuracy',xticks=rounds)
    for ax in axes: ax.grid(alpha=.2)
    axes[1].legend(fontsize=7);axes[2].legend(fontsize=7)
    fig.savefig(out/'metrics_comparison.png',dpi=170);plt.close(fig)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--teacher',type=Path,default=Path('training-runs/conditional-baseline/cosine/model.pt'))
    p.add_argument('--rounds',type=int,default=10)
    p.add_argument('--particles',type=int,default=2048)
    p.add_argument('--steps',type=int,default=320)
    p.add_argument('--seed',type=int,default=31415)
    a=p.parse_args()
    if a.output.exists(): p.error('Choose fresh comparison output')
    if a.rounds<1 or a.particles<32 or a.steps<32:p.error('Invalid counts')
    torch.set_num_threads(1);a.output.mkdir(parents=True)
    teacher,ck=load_conditional(a.teacher)
    models=[teacher];checkpoints=[a.teacher]
    previous=a.teacher
    hashes=[]
    for i in range(1,a.rounds+1):
        path=a.root/'cosine'/f'round-{i}'/'velocity.pt'
        model,ck=load_ve_reflow(path)
        assert ck['source_family']=='cosine' and ck['reflow_round']==i
        assert ck['teacher_sha256']==hashlib.sha256(previous.read_bytes()).hexdigest()
        assert all(torch.isfinite(v).all() for v in model.state_dict().values())
        models.append(model);checkpoints.append(path);previous=path
    for path in checkpoints: hashes.append(dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    times=np.linspace(0,1,a.steps+1)
    z=torch.randn(a.particles,1,generator=torch.Generator().manual_seed(a.seed))
    ids=z[:,0].argsort()[torch.linspace(0,a.particles-1,32).round().long()].numpy()
    reports={}
    for case,values in [('custom',([-2.2,2.7],[.16,.81],[.65,.35])),('separated',([-3.,3.],[.25,.25],[.5,.5]))]:
        out=a.output/case;out.mkdir()
        c=canonical_condition(*values);config=mixture_from_condition(c)
        target,_=sample_target(config,a.particles,torch.Generator().manual_seed(a.seed+1))
        target2,_=sample_target(config,a.particles,torch.Generator().manual_seed(a.seed+2))
        target,target2=target[:,0].numpy(),target2[:,0].numpy()
        paths=[];finals=[];singles=[];dense=[];few=[]
        for i,model in enumerate(models):
            assert model.domain.contains(c)
            field=FixedCondition(model,c)
            endpoint,path,_=simulate_flow(field,z,times,torch.arange(a.particles),'heun')
            refined,_,_=simulate_flow(field,z[:512],np.linspace(0,1,2*a.steps+1),[],'heun')
            error=np.abs(refined-endpoint[:512])
            dense.append(dict(round=i,target_w1=empirical_w1(endpoint,target),
                              paired_mae_to_original_teacher=float(np.abs(endpoint-finals[0]).mean()) if i else 0.,
                              reference_refinement_mae=float(error.mean()),reference_refinement_max=float(error.max()),
                              **straightness(path,times)))
            finals.append(endpoint);paths.append(path[:,ids])
            for steps in [1,2,4,8,16,32]:
                f,_,_=simulate_flow(field,z,np.linspace(0,1,steps+1),[],'euler')
                few.append(dict(round=i,steps=steps,nfe=steps,target_w1=empirical_w1(f,target),
                                mae_to_own_dense=float(np.abs(f-endpoint).mean()),
                                mae_to_original_teacher_dense=float(np.abs(f-finals[0]).mean())))
                if steps==1: singles.append(f)
            print(f'{case} round {i}: dense W1={dense[-1]["target_w1"]:.5f}, chord={dense[-1]["chord_mse"]:.5g}, refinement={error.mean():.3g}',flush=True)
        report=dict(case=case,condition=c[0].tolist(),mixture=config.to_dict(),particles=a.particles,seed=a.seed,
                    reference_steps=a.steps,reference_solver='heun',refinement_steps=2*a.steps,
                    target_sample_baseline_w1=empirical_w1(target,target2),dense=dense,few_step=few,
                    checkpoint_hashes=hashes,
                    notes=['Uploaded rounds 1-3 retained byte for byte; rounds 4-10 use the same conditional-domain training protocol.',
                           'Every student uses endpoints of its immediately preceding teacher; all students use linear endpoint paths.',
                           'Evaluated in natural model time, without the separate browser Cos-Sin time warp.',
                           'Same unseen source and target samples across rounds; 32 identical traced particle IDs.',
                           'Reflow inherits and can accumulate teacher distribution error; target improvement is not guaranteed.',
                           'Empirical target-target W1 is a finite-sample baseline, not a confidence interval.'])
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        for name,rows in [('dense_metrics',dense),('few_step_metrics',few)]:
            with (out/f'{name}.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        paths,finals,singles=np.stack(paths),np.stack(finals),np.stack(singles)
        np.savez_compressed(out/'samples.npz',times=times,initial=z[:,0].numpy(),condition=c.numpy(),
                            trace_indices=ids,target=target,trajectories=paths,final=finals,one_step=singles)
        selected=sorted(set(i for i in [0,1,3,5,a.rounds] if i<=a.rounds))
        plot(out,times,paths,finals,singles,target,config,dense,few,selected,'selected_rounds.png')
        plot(out,times,paths,finals,singles,target,config,dense,few,list(range(a.rounds+1)),'all_rounds.png')
        metrics_plot(out,dense,few);reports[case]=report
    (a.output/'summary.json').write_text(json.dumps(reports,indent=2)+'\n')
    print('All comparisons saved to',a.output,flush=True)


if __name__=='__main__':main()
