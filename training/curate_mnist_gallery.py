"""Select generated examples by pixel-space MNIST similarity; keep raw gallery."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from .visualize_mnist_flow import save_image

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('training-runs/mnist-flow-3d-e100-1280/trajectories.npz'))
    p.add_argument('--output',type=Path,default=Path('public/mnist'))
    a=p.parse_args();torch.set_num_threads(4)
    source=json.loads(a.input.with_name('report.json').read_text())
    with np.load(a.input) as d:images=torch.from_numpy(d['images'][-1].copy())
    raw=Path('training-runs/data/MNIST/raw')
    pixels=np.fromfile(raw/'t10k-images-idx3-ubyte',dtype=np.uint8,offset=16).reshape(-1,784)
    labels=torch.from_numpy(np.fromfile(raw/'t10k-labels-idx1-ubyte',dtype=np.uint8,offset=8).astype(np.int64))
    refs=torch.cat([torch.where(labels==k)[0][:500] for k in range(10)])
    reference=torch.from_numpy(pixels[refs.numpy()].copy()).float()/127.5-1
    distances=torch.cdist(images.flatten(1),reference)
    near,neighbors=distances.topk(15,largest=False)
    votes=torch.nn.functional.one_hot(labels[refs[neighbors]],10).float().mean(1)
    confidence,predicted=votes.max(1)
    score=near[:,:5].mean(1)*(2-confidence)
    chosen=[]
    for digit in range(10):
        candidates=torch.where(predicted==digit)[0]
        count=7 if digit<4 else 6
        if len(candidates)<count:raise ValueError(f'Not enough generated samples for {digit}')
        chosen.extend(candidates[score[candidates].argsort()[:count]].tolist())
    # Replace five clear samples with less typical, unedited outputs.
    atypical=[]
    for digit in [0,2,3,5,8]:
        candidates=torch.where(predicted==digit)[0]
        ranked=candidates[score[candidates].argsort()].tolist()
        percentile=.65 if digit==5 else .85
        replacement=ranked[round(percentile*(len(ranked)-1))]
        removed=next(j for j in reversed(chosen) if int(predicted[j])==digit)
        chosen[chosen.index(removed)]=replacement
        atypical.append(replacement)
    np.random.default_rng(42).shuffle(chosen)
    assert len(set(chosen))==64
    a.output.mkdir(parents=True,exist_ok=True)
    save_image((images[chosen]+1)/2,a.output/'curated.png',nrow=8)
    checkpoint=Path(source['checkpoint'])
    record=dict(sourceCheckpoint=f"{checkpoint.parent.name}/{checkpoint.name}",checkpointSHA256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),epochs=source['epoch'],steps=source['steps'],seed=source['seed'],poolSize=len(images),selectedCount=64,shuffleSeed=42,atypicalCount=5,method='59 nearest-neighbor similarity selections plus 5 less typical examples at the 85th percentile of within-digit dissimilarity score for digits 0,2,3,8 and 65th for digit 5; shuffled with seed 42',selected=[dict(index=j,category='less_typical' if j in atypical else 'similar',estimatedDigit=int(predicted[j]),neighborAgreement=float(confidence[j]),rankingScore=float(score[j])) for j in chosen],notes=['Generated images only; no real image substitution or pixel editing.','Curated gallery is not an unbiased quality evaluation.','Reference labels are used only for post-generation curation.'])
    (a.output/'curation.json').write_text(json.dumps(record,indent=2)+'\n')
    manifest_path=a.output/'results.json';manifest=json.loads(manifest_path.read_text())
    if manifest['epochs']!=source['epoch'] or manifest['steps']!=source['steps']:raise ValueError('Gallery/model metadata mismatch')
    manifest.update(curated='curated.png',curation=dict(samples=64,poolSize=len(images),atypicalCount=5,shuffleSeed=42,method='MNIST pixel-space nearest-neighbor similarity',details='curation.json'))
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print('Selected 64 generated examples from',len(images),'minimum neighbor agreement',float(confidence[chosen].min()))

if __name__=='__main__':main()
