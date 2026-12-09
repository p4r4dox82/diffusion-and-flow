from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('/Users/minjae/Works/3DLab/22_Lectures/02_Topics on System Software(Diffusion Models)/training-runs/mnist-flow-3d')
d=np.load(root/'trajectories.npz');t=d['times'];colors=plt.get_cmap('tab10')(d['pseudo_labels'][-1]);n=len(colors)
for name in ['semantic','pca']:
    xy=d[name]
    fig=plt.figure(figsize=(30,10));ax=fig.add_subplot(111,projection='3d')
    for j in range(n):ax.plot(t,xy[:,j,0],xy[:,j,1],color=colors[j],alpha=.48,lw=.8)
    ax.scatter(np.zeros(n),xy[0,:,0],xy[0,:,1],color='gray',s=8,alpha=.5)
    ax.scatter(np.ones(n),xy[-1,:,0],xy[-1,:,1],c=colors,s=14)
    if name=='semantic':
        for k in range(10):
            angle=2*np.pi*k/10
            ax.text(1.02,1.12*np.cos(angle),1.12*np.sin(angle),str(k),color=plt.get_cmap('tab10')(k),fontsize=13)
        ax.set(ylim=(-1.3,1.3),zlim=(-1.3,1.3))
    ax.set(xlim=(0,1),xlabel='Generation time (noise -> digit)',ylabel='Display Y' if name=='semantic' else 'PC1',zlabel='Display Z' if name=='semantic' else 'PC2')
    ax.set_box_aspect((5,2,2), zoom=1.0);ax.view_init(elev=18,azim=-60)
    ax.set_title('Actual DDPM trajectories | YZ: '+('label-based semantic display' if name=='semantic' else 'fixed PCA projection')+' | X: generation time | enlarged YZ plane',pad=15)
    fig.subplots_adjust(left=0,right=1,bottom=.05,top=.95)
    fig.savefig(root/f'{name}-flow-yz-wide.png',dpi=170,bbox_inches='tight');plt.close(fig)
print(root)
