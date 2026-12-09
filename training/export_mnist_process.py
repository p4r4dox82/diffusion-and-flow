"""Replay 16 curated particles with the original noise stream at 10-step intervals."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .visualize_mnist_flow import UNet,DDPM,save_image

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('training-runs/mnist-flow-3d-e100-1280/trajectories.npz'))
    p.add_argument('--output',type=Path,default=Path('public/mnist'))
    a=p.parse_args();torch.set_num_threads(4)
    curation=json.loads((a.output/'curation.json').read_text())
    manifest=json.loads((a.output/'results.json').read_text())
    source=json.loads(a.input.with_name('report.json').read_text())
    ids=np.random.default_rng(2026).choice([r['index'] for r in curation['selected']],16,replace=False)
    ck=torch.load(source['checkpoint'],map_location='cpu',weights_only=True)
    torch.manual_seed(source['seed'])
    model=UNet(ck['width']).eval();model.load_state_dict(ck.get('ema',ck['model']))
    ddpm=DDPM(ck['steps'],'cpu')
    # Match original constructor and full-pool random draws. Evaluate only selected
    # images because U-Net GroupNorm never couples different batch elements.
    pool=source['particles'];initial=torch.randn(pool,1,28,28);x=initial[ids].clone()
    with np.load(a.input) as d:
        assert torch.equal(initial[ids],torch.from_numpy(d['images'][0,ids]))
        expected=torch.from_numpy(d['images'][-1,ids].copy())
    reverse=[];snapshots={ddpm.steps:x.clone()}
    for i in reversed(range(ddpm.steps)):
        eps=model(x,torch.full((16,),i,dtype=torch.long))
        clean=((x-(1-ddpm.abar[i]).sqrt()*eps)/ddpm.abar[i].sqrt()).clamp(-1,1)
        x=ddpm.coef1[i]*clean+ddpm.coef2[i]*x
        if i>0:x+=ddpm.variance[i].sqrt()*torch.randn(pool,1,28,28)[ids]
        if i%10==0:snapshots[i]=x.clone()
    error=float((x-expected).abs().max())
    if error>.005:raise ValueError(f'Replay mismatch: {error}')
    # Use original saved endpoint; batch-size roundoff only in replay intermediates.
    snapshots[0]=expected
    for step in range(ddpm.steps,-1,-10):
        filename=f'curated-reverse-{step}.png';save_image((snapshots[step].clamp(-1,1)+1)/2,a.output/filename,nrow=8)
        reverse.append(dict(step=step,image=filename))
    noise=torch.randn(expected.shape,generator=torch.Generator().manual_seed(2026))
    forward=[]
    for step in range(0,ddpm.steps+1,10):
        image=expected if step==0 else ddpm.noisy(expected,torch.full((16,),step-1,dtype=torch.long),noise)
        filename=f'curated-forward-{step}.png';save_image((image.clamp(-1,1)+1)/2,a.output/filename,nrow=8)
        forward.append(dict(step=step,image=filename))
    manifest.update(reverse=reverse,forward=forward,process=dict(samples=16,selectionSeed=2026,sourceIndices=ids.tolist(),stepInterval=10,forwardSource='curated_generated',replayMaxPixelError=error,notes='Same selected generated images in both directions. Reverse replays original full-pool noise stream; minor numerical differences from smaller inference batch.'))
    (a.output/'results.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Exported 21 reverse + 21 forward frames; max replay pixel error:',error)

if __name__=='__main__':main()
