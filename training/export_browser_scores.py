"""Export the trained conditional VP/VE MLPs for local browser inference."""
import json
from pathlib import Path
import torch
from .conditional import load_conditional
root=Path('public/score-models');root.mkdir(parents=True,exist_ok=True)
for kind in ['vp','ve']:
    model,ck=load_conditional(Path('training-runs/conditional-baseline')/kind/'model.pt')
    layers=[dict(weight=layer.weight.detach().tolist(),bias=layer.bias.detach().tolist()) for layer in model.net if isinstance(layer,torch.nn.Linear)]
    data=dict(kind=kind,steps=ck['steps'],domain=ck['condition_domain'],diffusion=ck['diffusion'],epsilon=ck['time_epsilon'],frequencies=model.frequencies.tolist(),low=model.condition_low.tolist(),high=model.condition_high.tolist(),layers=layers)
    (root/f'{kind}.json').write_text(json.dumps(data,separators=(',',':')))
    x=torch.tensor([[-5.],[-1.],[0.],[2.],[8.]])
    t=torch.tensor([[.01],[.1],[.3],[.6],[.99]])
    c=torch.tensor([[-3.,3.,.25,.25,.5]])
    with torch.no_grad():expected=model(x,t,c).flatten().tolist()
    (root/f'{kind}-validation.json').write_text(json.dumps(dict(x=x.flatten().tolist(),t=t.flatten().tolist(),condition=c.flatten().tolist(),expected=expected)))
print('Exported conditional VP/VE checkpoints')
