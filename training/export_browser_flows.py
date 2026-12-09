"""Export learned conditional FM/Reflow and legacy fixed-target weights for browser inference.
Run from repository root: python -m training.export_browser_flows
"""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from .conditional import load_conditional
from .flow import load_flow


def weights(model):
    return [dict(weight=layer.weight.detach().tolist(), bias=layer.bias.detach().tolist())
            for layer in model.modules() if isinstance(layer, torch.nn.Linear)]


def source(path):
    return dict(checkpoint=path.as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conditional-reflow',type=Path,default=Path('training-runs/conditional-reflow-web'))
    args=parser.parse_args()
    root=Path('public/flow-models');root.mkdir(parents=True,exist_ok=True)
    validation=[]
    fm=[]
    for kind in ('linear','cosine'):
        path=Path('training-runs/conditional-baseline')/kind/'model.pt'
        model,ck=load_conditional(path)
        raw=dict(id=kind,label='FM Linear' if kind=='linear' else 'FM Cosine / Sine',conditioned=True,
                 kind=kind,steps=ck['steps'],domain=ck['condition_domain'],frequencies=model.frequencies.tolist(),
                 low=model.condition_low.tolist(),high=model.condition_high.tolist(),layers=weights(model),**source(path))
        fm.append(raw)
        for c in [[-3.,3.,.25,.25,.5],[-2.2,2.7,.16,.81,.65],[-4.,4.,.09,1.44,.1]]:
            x=torch.tensor([[-5.],[-1.],[0.],[2.],[8.]])
            t=torch.tensor([[0.],[.1],[.3],[.6],[1.]])
            with torch.no_grad():expected=model(x,t,torch.tensor([c])).flatten().tolist()
            validation.append(dict(group='fm',model=kind,x=x.flatten().tolist(),t=t.flatten().tolist(),condition=c,expected=expected))
    (root/'fm.json').write_text(json.dumps(dict(models=fm),separators=(',',':')))
    specs=[('custom','사용자 정의 · Reflow 1–3회',Path('training-runs/conditional-reflow-custom-3rounds-20261209'),True)]
    specs += [(name,label,Path('training-runs/reflow-baseline')/name,False) for name,label in [('separated','분리된 두 모드'),('close','가까운 두 모드'),('imbalanced','불균형 혼합')]]
    presets=[]
    for preset,label,folder,custom in specs:
        paths=([folder/'teacher-fixed/velocity.pt']+[folder/f'round-{r}/velocity.pt' for r in range(1,4)]) if custom else [Path('training-runs/flow-linear-baseline')/preset/'velocity.pt',folder/'velocity.pt']
        models=[];condition=None
        for i,path in enumerate(paths):
            model,ck=load_flow(path,'cpu')
            m=ck['mixture'];condition=[*m['means'],*[v*v for v in m['stds']],m['weights'][0]]
            raw=dict(id='teacher' if i==0 else f'reflow-{i}',label=('Teacher · '+('Cosine / Sine' if custom else 'Linear')) if i==0 else f'Reflow {i}회',
                     conditioned=False,kind=ck['path'],steps=ck['steps'],round=ck.get('reflow_round',0),condition=condition,
                     frequencies=model.frequencies.tolist(),layers=weights(model),**source(path))
            models.append(raw)
            x=torch.tensor([[-5.],[-1.],[0.],[2.],[8.]])
            t=torch.tensor([[0.],[.1],[.3],[.6],[1.]])
            with torch.no_grad():expected=model(x,t).flatten().tolist()
            validation.append(dict(group=preset,model=raw['id'],x=x.flatten().tolist(),t=t.flatten().tolist(),condition=condition,expected=expected))
        filename=f'reflow-{preset}.json'
        (root/filename).write_text(json.dumps(dict(models=models,condition=condition,preset=preset),separators=(',',':')))
        presets.append(dict(id=preset,label=label,condition=condition,file=filename))
    fixed_index=dict(default='custom',presets=presets)
    (root/'reflow-fixed.json').write_text(json.dumps(fixed_index,indent=2))
    conditional_paths=sorted(args.conditional_reflow.glob('round-*/model.pt'),key=lambda p:int(p.parent.name.split('-')[-1]))
    if conditional_paths:
        first=torch.load(conditional_paths[0],map_location='cpu',weights_only=True)
        teacher_raw=next((raw for raw in fm if raw['sha256']==first['teacher_sha256']),None)
        if teacher_raw is None:raise ValueError('Conditional Reflow teacher does not match either exported FM checkpoint')
        models=[dict(teacher_raw,id='teacher',label='Teacher · Conditional '+teacher_raw['label'].removeprefix('FM '),round=0)]
        for path in conditional_paths:
            model,ck=load_conditional(path)
            if ck['condition_domain']!=teacher_raw['domain']:
                raise ValueError('Conditional teacher/student domains differ')
            raw=dict(id=f'reflow-{ck["reflow_round"]}',label=f'Reflow {ck["reflow_round"]}회 · Conditional',conditioned=True,
                     kind=ck['kind'],steps=ck['steps'],round=ck['reflow_round'],domain=ck['condition_domain'],
                     frequencies=model.frequencies.tolist(),low=model.condition_low.tolist(),high=model.condition_high.tolist(),
                     layers=weights(model),teacher_steps=ck['teacher_steps'],train_pairs=ck['train_pairs'],**source(path))
            models.append(raw)
            for c in [[-3.,3.,.25,.25,.5],[-2.2,2.7,.16,.81,.65],[-4.,4.,.09,1.44,.1]]:
                x=torch.tensor([[-5.],[-1.],[0.],[2.],[8.]])
                t=torch.tensor([[0.],[.1],[.3],[.6],[1.]])
                with torch.no_grad():expected=model(x,t,torch.tensor([c])).flatten().tolist()
                validation.append(dict(group='reflow',model=raw['id'],x=x.flatten().tolist(),t=t.flatten().tolist(),condition=c,expected=expected))
        (root/'reflow.json').write_text(json.dumps(dict(models=models),separators=(',',':')))
    else:
        (root/'reflow.json').write_text(json.dumps(fixed_index,indent=2))
    (root/'validation.json').write_text(json.dumps(validation,indent=2))
    print(f'Exported {len(fm)} conditional FM models, {len(conditional_paths)} conditional Reflow rounds and {len(presets)} legacy target groups; {len(validation)} validation cases.')


if __name__=='__main__':main()
