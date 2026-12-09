"""Rotate saved MNIST trajectories and filter by final estimated digit."""
import argparse
from pathlib import Path
import numpy as np


def load_coordinates(path, projection, traces=None, digits=None):
    with np.load(path) as data:
        coordinates=data[projection].copy()
        times=data['times'].copy()
        labels=data['pseudo_labels'][-1].copy()
    if coordinates.shape!=(len(times),len(labels),2):
        raise ValueError('Inconsistent trajectory dimensions')
    ids=np.arange(len(labels))
    if digits is not None:ids=ids[np.isin(labels,digits)]
    if traces is not None and len(ids)>traces:
        ids=ids[np.linspace(0,len(ids)-1,traces).round().astype(int)]
    return coordinates[:,ids],times,labels[ids]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    default=Path('training-runs/mnist-flow-3d-e100-1280/trajectories.npz')
    if not default.exists():default=Path('training-runs/mnist-flow-3d-1280/trajectories.npz')
    if not default.exists():default=Path('training-runs/mnist-flow-3d/trajectories.npz')
    parser.add_argument('--input',type=Path,default=default)
    parser.add_argument('--projection',choices=['semantic','pca'],default='semantic')
    parser.add_argument('--traces',type=int,help='Optional maximum; default shows all saved particles')
    parser.add_argument('--digits',nargs='+',type=int,choices=range(10),help='Initially selected digits')
    parser.add_argument('--backend',help='GUI backend, e.g. MacOSX or TkAgg')
    parser.add_argument('--save-preview',type=Path,help='Save current view without opening a GUI')
    args=parser.parse_args()
    if args.traces is not None and args.traces<1:parser.error('--traces must be positive')
    import matplotlib
    if args.save_preview:matplotlib.use('Agg')
    elif args.backend:matplotlib.use(args.backend)
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider,Button,CheckButtons
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    coordinates,times,labels=load_coordinates(args.input,args.projection,args.traces)
    colors=plt.get_cmap('tab10')(labels)
    positions=np.empty((*coordinates.shape[:2],3))
    positions[:,:,0]=times[:,None];positions[:,:,1:]=coordinates
    selected=np.ones(10,dtype=bool) if args.digits is None else np.isin(np.arange(10),args.digits)
    fig=plt.figure(figsize=(20,9));ax=fig.add_subplot(111,projection='3d')
    fig.subplots_adjust(left=.02,right=.85,bottom=.18,top=.9)
    lines=Line3DCollection([],linewidths=.65,alpha=.4);ax.add_collection3d(lines,autolim=False)
    start=ax.scatter([],[],[],color='gray',s=6,alpha=.25)
    points=ax.scatter([],[],[],s=16,alpha=.8)
    if args.projection=='semantic':
        for k in range(10):
            angle=2*np.pi*k/10
            ax.text(1.03,1.12*np.cos(angle),1.12*np.sin(angle),str(k),color=plt.get_cmap('tab10')(k),fontsize=13)
        ax.set(ylim=(-1.3,1.3),zlim=(-1.3,1.3))
    else:
        for axis,setter in [(0,ax.set_ylim),(1,ax.set_zlim)]:
            low,high=coordinates[:,:,axis].min(),coordinates[:,:,axis].max()
            pad=max(float(high-low)*.05,.1);setter(low-pad,high+pad)
    ax.set(xlim=(0,1),xlabel='Generation time: noise -> digit',ylabel='Display Y' if args.projection=='semantic' else 'PC1',zlabel='Display Z' if args.projection=='semantic' else 'PC2')
    ax.set_box_aspect((5,2,2));ax.view_init(elev=18,azim=-60)
    title=ax.set_title('')
    slider=Slider(fig.add_axes([.18,.075,.52,.03]),'Time',0,len(times)-1,valinit=len(times)-1,valstep=1)
    counts=np.bincount(labels,minlength=10)
    check_names=[f'{k} ({counts[k]})' for k in range(10)]
    check_ax=fig.add_axes([.87,.3,.11,.5]);check_ax.set_title('Estimated digit')
    checks=CheckButtons(check_ax,check_names,selected.tolist())
    def update(value=None):
        end=int(slider.val);mask=selected[labels];indices=np.where(mask)[0]
        lines.set_segments([positions[:end+1,j] for j in indices]);lines.set_color(colors[mask])
        start._offsets3d=tuple(positions[0,mask].T)
        points._offsets3d=tuple(positions[end,mask].T);points.set_facecolors(colors[mask]);points.set_edgecolors(colors[mask])
        kind='Label-based semantic display' if args.projection=='semantic' else 'Fixed PCA projection'
        title.set_text(f'MNIST DDPM | {kind} | {mask.sum()}/{len(labels)} particles')
        slider.valtext.set_text(f'{times[end]:.2f}');fig.canvas.draw_idle()
    def toggle(label):
        k=check_names.index(label);selected[k]=not selected[k];update()
    checks.on_clicked(toggle);slider.on_changed(update)
    all_button=Button(fig.add_axes([.87,.22,.05,.04]),'All')
    none_button=Button(fig.add_axes([.93,.22,.05,.04]),'None')
    def set_all(enabled):
        checks.eventson=False
        for k,current in enumerate(checks.get_status()):
            if current!=enabled:checks.set_active(k)
        checks.eventson=True;selected[:]=enabled;update()
    all_button.on_clicked(lambda event:set_all(True));none_button.on_clicked(lambda event:set_all(False))
    reset=Button(fig.add_axes([.73,.07,.1,.04]),'Reset view')
    def reset_view(event):ax.view_init(elev=18,azim=-60);fig.canvas.draw_idle()
    reset.on_clicked(reset_view)
    fig.text(.5,.02,'Drag: rotate | Time: generation progress | Checkboxes: final 15-NN estimated digits (not ground truth)',ha='center')
    update()
    if args.save_preview:fig.savefig(args.save_preview,dpi=120,bbox_inches='tight');plt.close(fig)
    else:plt.show()


if __name__=='__main__':main()
