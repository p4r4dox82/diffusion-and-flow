"""Export independently trained VP/VE-path conditional FM velocities for the web."""
import hashlib
import json
from pathlib import Path
import torch
from .vp_path_flow import load_vp_flow
from .ve_path_flow import load_ve_flow


def main():
    root=Path('public/flow-models');root.mkdir(parents=True,exist_ok=True)
    validation=[]
    for kind,loader in [('vp',load_vp_flow),('ve',load_ve_flow)]:
        path=Path(f'training-runs/{kind}-path-fm-20000/velocity.pt')
        model,ck=loader(path)
        field=model.field
        layers=[dict(weight=l.weight.detach().tolist(),bias=l.bias.detach().tolist()) for l in field.net if isinstance(l,torch.nn.Linear)]
        raw=dict(id=f'{kind}-fm',label=f'FM · {kind.upper()} diffusion path',kind=kind,pathFamily=kind,
                 velocityParameterization='vp-residual' if kind=='vp' else 've-scaled',conditioned=True,
                 steps=ck['steps'],domain=ck['condition_domain'],diffusion=ck['diffusion'],epsilon=ck['time_epsilon'],
                 priorStd=model.schedule.prior_std,frequencies=field.frequencies.tolist(),low=field.condition_low.tolist(),
                 high=field.condition_high.tolist(),layers=layers,checkpoint=path.as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (root/f'fm-{kind}.json').write_text(json.dumps(dict(models=[raw]),separators=(',',':')))
        for condition in [[-3.,3.,.25,.25,.5],[-2.2,2.7,.16,.81,.65],[-4.,4.,.09,1.44,.1]]:
            u=torch.tensor([[0.],[.2],[.5],[.8],[1-ck['time_epsilon']]])
            alpha,sigma=model.schedule.kernel(1-u)
            m1,m2,v1,v2,w=condition
            mean=w*m1+(1-w)*m2;variance=w*v1+(1-w)*v2+w*(1-w)*(m1-m2)**2
            x=alpha*mean+(alpha.square()*variance+sigma.square()).sqrt()*torch.tensor([[-2.],[-1.],[0.],[1.],[2.]])
            with torch.no_grad():expected=model(x,u,torch.tensor([condition])).flatten().tolist()
            validation.append(dict(kind=kind,x=x.flatten().tolist(),t=u.flatten().tolist(),condition=condition,expected=expected))
    (root/'fm-paths.json').write_text(json.dumps(dict(default='vp',paths=[dict(id='vp',label='VP',file='fm-vp.json'),dict(id='ve',label='VE',file='fm-ve.json'),dict(id='linear',label='Linear',file='fm.json'),dict(id='cosine',label='Cos / Sin',file='fm.json')]),indent=2))
    (root/'diffusion-path-validation.json').write_text(json.dumps(validation,indent=2))
    print(f'Exported VP/VE FM and {len(validation)} PyTorch validation cases.')


if __name__=='__main__':main()
