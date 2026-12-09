"""Export saved MNIST trajectories without image tensors for the website."""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input',type=Path,default=Path('training-runs/mnist-flow-3d-e100-1280/trajectories.npz'))
p.add_argument('--output',type=Path,default=Path('public/mnist-flow'))
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
with np.load(a.input) as d:
    frames,particles,_=d['semantic'].shape
    for key in ['semantic','pca']:
        assert np.isfinite(d[key]).all()
        np.asarray(d[key],dtype='<f4').tofile(a.output/f'{key}.bin')
    report=json.loads(a.input.with_name('report.json').read_text())
    metadata=dict(frames=frames,particles=particles,times=d['times'].tolist(),labels=d['pseudo_labels'][-1].tolist(),epochs=report['epoch'],steps=report['steps'],seed=report['seed'],pcaVariance=report['pca_2d_explained_variance'],layout='float32 little endian [frame,particle,coordinate]',labelMethod='15-NN in 32D PCA; estimated labels',semanticMapping=report['semantic_mapping'])
(a.output/'metadata.json').write_text(json.dumps(metadata,separators=(',',':'))+'\n')
print(f'Exported {frames} frames x {particles} particles to {a.output}')
