"""Replot existing VP/VE simulation outputs as separate website figures."""
from pathlib import Path
import json
import numpy as np
from .data import MixtureConfig
from .sample_score import plot_comparison

root=Path('training-runs/comparisons/vp-ve-baseline-vezoom/separated')
report=json.loads((root/'report.json').read_text())
settings=report['settings'];mixture=settings['mixture']
config=MixtureConfig(means=tuple(mixture['means']),stds=tuple(mixture['stds']),weights=tuple(mixture['weights']))
with np.load(root/'samples.npz') as data:
    for kind,indices in [('vp',[0,1]),('ve',[2,3])]:
        out=Path('public/score-diagrams')/kind;out.mkdir(parents=True,exist_ok=True)
        labels=data['methods'][indices].tolist()
        selected=dict(settings,prior_stds=[settings['prior_stds'][i] for i in indices])
        plot_comparison(out,data['times'],data['trajectories'][indices],data['final'][indices],data['initial'][indices],data['target'],data['trace_indices'],labels,{k:report['metrics'][k] for k in labels},config,selected,False,data['early_times'],data['early_samples'][indices])
        print('Exported',out/'comparison.png')
