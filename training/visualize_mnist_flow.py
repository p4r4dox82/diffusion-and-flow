"""Project actual MNIST DDPM trajectories; never changes the trained model."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ast,math
from torch import nn
from torch.nn import functional as F
# Load only model definitions, so inspecting checkpoints needs no torchvision.
_tree=ast.parse(Path(__file__).with_name('train_mnist.py').read_text())
exec(compile(ast.Module(body=[n for n in _tree.body if isinstance(n,ast.ClassDef)],type_ignores=[]),'train_mnist.py','exec'))
def save_image(images,path,nrow=16):
    from PIL import Image
    arr=images[:,0].numpy();n=len(arr);h,w=arr.shape[1:]
    grid=np.zeros(((n+nrow-1)//nrow*(h+2),nrow*(w+2)),dtype=np.uint8)
    for i,img in enumerate(arr):grid[(i//nrow)*(h+2):(i//nrow)*(h+2)+h,(i%nrow)*(w+2):(i%nrow)*(w+2)+w]=(img.clip(0,1)*255).astype(np.uint8)
    Image.fromarray(grid).save(path)

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=Path('training-runs/mnist-quality/latest.pt'))
    p.add_argument('--output',type=Path,default=Path('training-runs/mnist-flow-3d'))
    p.add_argument('--particles',type=int,default=128)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--batch-size',type=int,default=128)
    a=p.parse_args()
    if a.output.exists():p.error('output already exists')
    if min(a.particles,a.batch_size)<1:p.error('counts must be positive')
    torch.set_num_threads(4);torch.manual_seed(a.seed)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=UNet(ck['width']).eval();model.load_state_dict(ck.get('ema',ck['model']))
    ddpm=DDPM(ck['steps'],'cpu')
    from types import SimpleNamespace
    raw=Path('training-runs/data/MNIST/raw')
    pixels=np.fromfile(raw/'t10k-images-idx3-ubyte',dtype=np.uint8,offset=16).reshape(-1,28,28)
    targets=np.fromfile(raw/'t10k-labels-idx1-ubyte',dtype=np.uint8,offset=8)
    data=SimpleNamespace(data=torch.from_numpy(pixels),targets=torch.from_numpy(targets.astype(np.int64)))
    # Balanced reference set; the same mapping applies to every timestep.
    ids=torch.cat([torch.where(data.targets==k)[0][:500] for k in range(10)])
    ref=data.data[ids].float().flatten(1)/127.5-1;labels=data.targets[ids]
    mean=ref.mean(0);centered=ref-mean
    _,basis=torch.linalg.eigh(centered.T@centered/(len(ref)-1));basis=basis[:,-32:].flip(1)
    reference=centered@basis
    variance=reference.var(0).sum()/centered.var(0).sum()
    xy_variance=reference[:,:2].var(0).sum()/centered.var(0).sum()
    angles=torch.arange(10)*2*torch.pi/10
    anchors=torch.stack([angles.cos(),angles.sin()],1)
    def embed(flat):
        pcs=(flat-mean)@basis
        distances=torch.cdist(pcs,reference)
        values,neighbors=distances.topk(15,largest=False)
        votes=torch.nn.functional.one_hot(labels[neighbors],10).float().mean(1)
        # A semantic display coordinate, not an intrinsic latent space.
        semantic=votes@anchors
        return pcs[:,:2].numpy(),semantic.numpy(),votes.argmax(1).numpy()
    x=torch.randn(a.particles,1,28,28);frames=[x.clone()];times=[0.]
    print('Sampling frozen checkpoint on CPU...',flush=True)
    for i in reversed(range(ddpm.steps)):
        eps=torch.cat([model(batch,torch.full((len(batch),),i,dtype=torch.long)) for batch in x.split(a.batch_size)])
        clean=((x-(1-ddpm.abar[i]).sqrt()*eps)/ddpm.abar[i].sqrt()).clamp(-1,1)
        x=ddpm.coef1[i]*clean+ddpm.coef2[i]*x
        if i>0:x+=ddpm.variance[i].sqrt()*torch.randn_like(x)
        if i%4==0:frames.append(x.clone());times.append(1-i/ddpm.steps)
        if i%20==0:print(f'Sampling: {ddpm.steps-i}/{ddpm.steps}',flush=True)
    images=torch.stack(frames);pca=[];semantic=[];pred=[]
    for frame in images:
        v,s,l=embed(frame.flatten(1));pca.append(v);semantic.append(s);pred.append(l)
    pca=np.stack(pca);semantic=np.stack(semantic);pred=np.stack(pred);times=np.array(times)
    colors=plt.get_cmap('tab10')(pred[-1]);a.output.mkdir(parents=True)
    for name,coordinates in [('semantic',semantic),('pca',pca)]:
        fig=plt.figure(figsize=(14,7));ax=fig.add_subplot(121,projection='3d');end=fig.add_subplot(122)
        for j in range(a.particles):
            ax.plot(coordinates[:,j,0],coordinates[:,j,1],times,color=colors[j],alpha=.45,lw=.8)
        ax.scatter(*coordinates[0].T,np.zeros(a.particles),color='gray',s=7,alpha=.4)
        ax.scatter(*coordinates[-1].T,np.ones(a.particles),c=colors,s=12)
        ax.set(xlabel='Display X' if name=='semantic' else 'PC1',ylabel='Display Y' if name=='semantic' else 'PC2',zlabel='Generation time (noise -> digit)',title='Actual DDPM samples, fixed projection')
        ax.view_init(elev=23,azim=-65)
        if name=='semantic':
            for k,(xx,yy) in enumerate(anchors.numpy()):
                end.text(xx*1.13,yy*1.13,str(k),color=plt.get_cmap('tab10')(k),ha='center',va='center',fontsize=16)
                ax.text(xx,yy,1.05,str(k),color=plt.get_cmap('tab10')(k))
            end.set(xlim=(-1.35,1.35),ylim=(-1.35,1.35),title='Final positions: 15-NN digit votes -> circular anchors')
            end.set_aspect('equal')
        else:
            end.scatter(*reference[:,:2].numpy().T,c=labels.numpy(),cmap='tab10',vmin=0,vmax=9,s=3,alpha=.12)
            for k in range(10):
                c=reference[labels==k,:2].mean(0);end.text(*c.numpy(),str(k),fontsize=15,weight='bold')
            end.set_title(f'Final samples + real MNIST; 2 PCs explain {float(xy_variance):.1%}')
        end.scatter(*coordinates[-1].T,c=colors,s=18,edgecolors='white',linewidths=.25)
        fig.suptitle('Semantic display (label-based, lossy; not learned 2D dynamics)' if name=='semantic' else 'Linear PCA projection of 784D image trajectories',fontsize=14)
        fig.tight_layout();fig.savefig(a.output/f'{name}-flow.png',dpi=160);plt.close(fig)
    save_image((x+1)/2,a.output/'generated.png',nrow=16)
    np.savez_compressed(a.output/'trajectories.npz',images=images.numpy(),times=times,pca=pca,semantic=semantic,pseudo_labels=pred,pca_basis=basis.numpy(),pca_mean=mean.numpy(),reference_indices=ids.numpy())
    report=dict(checkpoint=str(a.checkpoint.resolve()),epoch=ck['epoch'],particles=a.particles,seed=a.seed,steps=ddpm.steps,frames=len(times),pca_2d_explained_variance=float(xy_variance),pca_32d_explained_variance=float(variance),semantic_mapping='fixed 32D PCA -> 15 nearest real labeled test images -> class vote proportions -> 10 circular anchors',color='final 15-NN pseudo-label; not ground truth',notes=['No model retraining. EMA weights used if available.','Height is time, not a third image feature.','Semantic positions use real test labels and are only a display; 0-9 clusters are not learned latent dynamics.','PCA is linear and fixed across time; digit distributions overlap.','Paths are stochastic DDPM sample paths, not FM or probability-flow ODE.'])
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    assert np.isfinite(pca).all() and np.isfinite(semantic).all()
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
