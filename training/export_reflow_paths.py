"""Export selected Reflow rounds while preserving the actual round numbers."""
import argparse,json,hashlib
from pathlib import Path
import torch
from .ve_reflow import load_ve_reflow

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('training-runs/reflow-paths-web'))
    parser.add_argument('--rounds',nargs='+',type=int,default=[1,3,5,10])
    parser.add_argument('--families',nargs='+',choices=['linear','cosine','vp','ve'],default=['vp','ve'])
    args=parser.parse_args()
    if any(r<1 for r in args.rounds) or len(set(args.rounds))!=len(args.rounds):parser.error('rounds must be unique positive integers')
    missing=[str(args.source/f/('round-'+str(r))/'velocity.pt') for f in args.families for r in args.rounds if not (args.source/f/('round-'+str(r))/'velocity.pt').is_file()]
    if missing:parser.error('Missing checkpoints; existing exports were not changed: '+', '.join(missing))
    root=Path('public/flow-models');fm=json.loads((root/'fm.json').read_text())['models']
    validation_path=root/'reflow-path-validation.json'
    validation=[v for v in json.loads(validation_path.read_text()) if v['family'] not in args.families] if validation_path.exists() else []
    for family in args.families:
        teacher=next(m for m in fm if m['kind']==family) if family in ['linear','cosine'] else json.loads((root/f'fm-{family}.json').read_text())['models'][0]
        teacher=dict(teacher,id='teacher',label=f'Teacher · {family.upper()}',round=0)
        if family in ['vp','ve']:
            teacher['generationEnd']=1-teacher['epsilon'];teacher['epsilon']=0
        models=[teacher]
        for r in sorted(args.rounds):
            path=args.source/family/f'round-{r}'/'velocity.pt';model,ck=load_ve_reflow(path);field=model.field
            if ck['reflow_round']!=r:raise ValueError(f'Checkpoint round mismatch: {path}')
            if ck.get('source_family',family)!=family:raise ValueError(f'Teacher family mismatch: {path}')
            if r==1 and ck.get('teacher_sha256')!=teacher['sha256']:raise ValueError(f'Original teacher checksum mismatch: {path}')
            raw=dict(id=f'reflow-{r}',label=f'Reflow {r}회 · {family.upper()} teacher',round=r,kind='linear',conditioned=True,steps=ck['steps'],domain=ck['condition_domain'],priorStd=ck['prior_std'],inputScale=ck['prior_std'],outputScale=ck['prior_std'],frequencies=field.frequencies.tolist(),low=field.condition_low.tolist(),high=field.condition_high.tolist(),layers=[dict(weight=l.weight.detach().tolist(),bias=l.bias.detach().tolist()) for l in field.net if isinstance(l,torch.nn.Linear)],checkpoint=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            models.append(raw)
            for c in [[-3.,3.,.25,.25,.5],[-2.2,2.7,.16,.81,.65]]:
                x=torch.tensor([[-2.],[-1.],[0.],[1.],[2.]])*ck['prior_std'];t=torch.tensor([[0.],[.2],[.5],[.8],[1.]])
                with torch.no_grad():expected=model(x,t,torch.tensor([c])).flatten().tolist()
                validation.append(dict(family=family,model=raw['id'],x=x.flatten().tolist(),t=t.flatten().tolist(),condition=c,expected=expected))
        (root/f'reflow-path-{family}.json').write_text(json.dumps(dict(models=models),separators=(',',':')))
    index_path=root/'reflow-paths.json'
    index=json.loads(index_path.read_text()) if index_path.exists() else dict(paths=[])
    paths={item['id']:item for item in index['paths']}
    for f in args.families:
        paths[f]=dict(id=f,label=f.upper() if f in ['vp','ve'] else 'Cos / Sin' if f=='cosine' else f.title(),file=f'reflow-path-{f}.json',rounds=sorted(args.rounds))
    index.update(default=args.families[0],rounds=sorted(args.rounds),paths=list(paths.values()))
    index_path.write_text(json.dumps(index,indent=2)+'\n')
    (root/'reflow-path-validation.json').write_text(json.dumps(validation,indent=2))
if __name__=='__main__':main()
