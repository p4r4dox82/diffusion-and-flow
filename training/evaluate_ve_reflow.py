"""Matched-prior comparison of VE score PF ODE, VE-path FM and one Reflow student."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from .conditional import load_conditional,canonical_condition,mixture_from_condition
from .ve_path_flow import load_ve_flow
from .ve_reflow import load_ve_reflow
from .compare_ve_path_flow import ScorePF,FlowField
from .data import PRESETS,sample_target
from .flow import simulate_flow
from .sample import empirical_w1
from .evaluate_reflow import straightness

class RescaledTime:
    def __init__(self,field,duration):self.field=field;self.duration=duration
    def __call__(self,x,t):return self.duration*self.field(x,self.duration*t)


def plot(output,times,paths,final,ones,target,config,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=report['methods'];colors=['#758795','#3974a5','#b57640']
    fig,axes=plt.subplots(3,3,figsize=(17,10),layout='constrained')
    for k,name in enumerate(names):
        for j in range(paths.shape[-1]):axes[k,0].plot(times,paths[k,:,j],lw=.75,color=plt.cm.viridis(j/(paths.shape[-1]-1)))
        axes[k,0].set(title=f'{name} | chord MSE {report["dense"][k]["chord_mse"]:.4g}',xlabel='Normalized generation time t',ylabel='Position x')
        for col,values,w1,title in [(1,final[k],report['dense'][k]['target_w1'],'Dense Heun'),(2,ones[k],report['few_step'][k*6]['target_w1'],'One-step Euler')]:
            low=min(values.min(),target.min())-.3;high=max(values.max(),target.max())+.3
            edges=np.linspace(low,high,90);grid=np.linspace(low,high,1000)
            density=sum(w*np.exp(-.5*((grid-m)/s)**2)/(s*np.sqrt(2*np.pi)) for w,m,s in zip(config.weights,config.means,config.stds))
            axes[k,col].hist(target,bins=edges,density=True,color='#ccd4d9',alpha=.5,label='Target samples')
            axes[k,col].hist(values,bins=edges,density=True,histtype='step',color=colors[k],lw=1.5,label=name)
            axes[k,col].plot(grid,density,'k--',lw=1,label='Target density')
            axes[k,col].set(title=f'{title} | target W1 {w1:.3f}',xlabel='Position x',ylabel='Density')
    for ax in axes.flat:ax.grid(alpha=.15)
    axes[2,1].legend(fontsize=7)
    fig.suptitle(f'{report["case"]} | same unseen VE prior particles | Reflow round 1\nTeacher u=0..0.999, student t=0..1; Reflow changes intermediate distributions',fontsize=12)
    fig.savefig(output/'comparison.png',dpi=155);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for name,color in zip(names,colors):
        rows=[r for r in report['few_step'] if r['method']==name]
        axes[0].plot([r['steps'] for r in rows],[r['mae_to_own_dense'] for r in rows],'-o',label=name,color=color)
        axes[1].plot([r['steps'] for r in rows],[r['target_w1'] for r in rows],'-o',label=name,color=color)
    axes[0].set(xscale='log',yscale='log',xlabel='Euler steps / NFE',ylabel='Paired MAE to own dense endpoint',title='Integration error')
    axes[1].set(xscale='log',yscale='log',xlabel='Euler steps / NFE',ylabel='Target empirical W1',title='Few-step generation')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(output/'few-step.png',dpi=160);plt.close(fig)

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--score',type=Path,default=Path('training-runs/conditional-baseline/ve/model.pt'))
    p.add_argument('--teacher',type=Path,default=Path('training-runs/ve-path-fm-20000/velocity.pt'))
    p.add_argument('--student',type=Path,default=Path('training-runs/ve-path-reflow-1/velocity.pt'))
    p.add_argument('--output',type=Path,default=Path('training-runs/ve-path-reflow-1-comparison'))
    p.add_argument('--particles',type=int,default=2048);p.add_argument('--steps',type=int,default=320);p.add_argument('--seed',type=int,default=31415)
    a=p.parse_args()
    if a.output.exists():p.error('Existing comparisons are preserved')
    if min(a.steps,a.particles)<32:p.error('At least 32 steps and particles required')
    torch.set_num_threads(1)
    score,sc=load_conditional(a.score);teacher,tc=load_ve_flow(a.teacher);student,rc=load_ve_reflow(a.student)
    assert rc['teacher_sha256']==hashlib.sha256(a.teacher.read_bytes()).hexdigest()
    a.output.mkdir(parents=True);duration=1-tc['time_epsilon'];times=np.linspace(0,1,a.steps+1)
    z=teacher.schedule.prior_std*torch.randn(a.particles,1,generator=torch.Generator().manual_seed(a.seed))
    ids=z[:,0].argsort()[torch.linspace(0,a.particles-1,32).round().long()].numpy()
    cases={k:canonical_condition(c.means,[s*s for s in c.stds],c.weights) for k,c in PRESETS.items()}
    cases['custom']=canonical_condition([-2.2,2.7],[.16,.81],[.65,.35])
    names=['VE score PF ODE','VE-path FM teacher','Reflow 1 student'];reports={}
    for name,c in cases.items():
        print('Evaluating',name,flush=True);config=mixture_from_condition(c)
        assert student.domain.contains(c)
        target,_=sample_target(config,a.particles,torch.Generator().manual_seed(a.seed+1));target=target[:,0].numpy()
        fields=[RescaledTime(ScorePF(score,c),duration),RescaledTime(FlowField(teacher,c),duration),FlowField(student,c)]
        paths=[];final=[];ones=[];dense=[];few=[]
        for k,field in enumerate(fields):
            endpoint,path,_=simulate_flow(field,z,times,torch.arange(a.particles),'heun')
            final.append(endpoint);paths.append(path[:,ids])
            dense.append(dict(method=names[k],target_w1=empirical_w1(endpoint,target),w1_to_teacher=empirical_w1(endpoint,final[1]) if k==2 else None,**straightness(path,times)))
            for steps in [1,2,4,8,16,32]:
                f,_,_=simulate_flow(field,z,np.linspace(0,1,steps+1),[],'euler')
                few.append(dict(method=names[k],steps=steps,nfe=steps,target_w1=empirical_w1(f,target),mae_to_own_dense=float(np.abs(f-endpoint).mean())))
                if steps==1:ones.append(f)
        report=dict(case=name,condition=c[0].tolist(),particles=a.particles,seed=a.seed,methods=names,reference_steps=a.steps,reference_solver='heun',teacher_time_end=duration,student_time_end=1,reflow_round=rc['reflow_round'],dense=dense,few_step=few,notes=['All methods use identical unseen initial positions.','Reflow learns teacher-generated endpoints, not real data pairs.','The straight-line Reflow path does not preserve VE intermediate marginals.','Student time 0..1 corresponds to complete teacher integration 0..0.999; teacher fields rescaled by chain rule.'])
        out=a.output/name;out.mkdir();paths=np.stack(paths);final=np.stack(final);ones=np.stack(ones)
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        np.savez_compressed(out/'samples.npz',times=times,initial=z.numpy(),target=target,trace_indices=ids,trajectories=paths,final=final,one_step=ones,condition=c.numpy())
        plot(out,times,paths,final,ones,target,config,report);reports[name]=report
        print(json.dumps(dict(case=name,dense=dense,one_step=[r for r in few if r['steps']==1])),flush=True)
    (a.output/'summary.json').write_text(json.dumps(reports,indent=2)+'\n')

if __name__=='__main__':main()
