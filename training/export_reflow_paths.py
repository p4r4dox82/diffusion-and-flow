"""Export four teacher families and three sequential Reflow students each."""
import json,hashlib
from pathlib import Path
import torch
from .ve_reflow import load_ve_reflow

def main():
    root=Path('public/flow-models');fm=json.loads((root/'fm.json').read_text())['models'];validation=[]
    for family in ['linear','cosine','vp','ve']:
        teacher=next(m for m in fm if m['kind']==family) if family in ['linear','cosine'] else json.loads((root/f'fm-{family}.json').read_text())['models'][0]
        teacher=dict(teacher,id='teacher',label=f'Teacher · {family.upper()}',round=0)
        if family in ['vp','ve']:
            teacher['generationEnd']=1-teacher['epsilon'];teacher['epsilon']=0
        models=[teacher]
        for r in range(1,4):
            path=Path(f'training-runs/reflow-paths-web/{family}/round-{r}/velocity.pt');model,ck=load_ve_reflow(path);field=model.field
            raw=dict(id=f'reflow-{r}',label=f'Reflow {r}회 · {family.upper()} teacher',round=r,kind='linear',conditioned=True,steps=ck['steps'],domain=ck['condition_domain'],priorStd=ck['prior_std'],inputScale=ck['prior_std'],outputScale=ck['prior_std'],frequencies=field.frequencies.tolist(),low=field.condition_low.tolist(),high=field.condition_high.tolist(),layers=[dict(weight=l.weight.detach().tolist(),bias=l.bias.detach().tolist()) for l in field.net if isinstance(l,torch.nn.Linear)],checkpoint=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            models.append(raw)
            for c in [[-3.,3.,.25,.25,.5],[-2.2,2.7,.16,.81,.65]]:
                x=torch.tensor([[-2.],[-1.],[0.],[1.],[2.]])*ck['prior_std'];t=torch.tensor([[0.],[.2],[.5],[.8],[1.]])
                with torch.no_grad():expected=model(x,t,torch.tensor([c])).flatten().tolist()
                validation.append(dict(family=family,model=raw['id'],x=x.flatten().tolist(),t=t.flatten().tolist(),condition=c,expected=expected))
        (root/f'reflow-path-{family}.json').write_text(json.dumps(dict(models=models),separators=(',',':')))
    (root/'reflow-paths.json').write_text(json.dumps(dict(default='cosine',paths=[dict(id=f,label=f.upper() if f in ['vp','ve'] else f.title(),file=f'reflow-path-{f}.json') for f in ['linear','cosine','vp','ve']]),indent=2))
    (root/'reflow-path-validation.json').write_text(json.dumps(validation,indent=2))
if __name__=='__main__':main()
