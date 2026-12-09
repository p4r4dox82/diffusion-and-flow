"""Extend uploaded conditional Reflow chains, preserving source checkpoints."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import torch
from .conditional import sample_conditions
from .train_conditional_reflow import batch
from .train_reflow_paths import endpoints, loss
from .ve_reflow import VEReflowVelocity, load_ve_reflow


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--families', nargs='+', choices=['linear','cosine','vp','ve'], required=True)
    p.add_argument('--source', type=Path, default=Path('training-runs/reflow-paths-web'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--rounds', type=int, default=10)
    p.add_argument('--from-round', type=int, default=3)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--teacher-steps', type=int, default=320)
    a=p.parse_args()
    if a.output.exists(): p.error('Choose a fresh output directory')
    if not 0<a.from_round<a.rounds or min(a.steps,a.teacher_steps)<1: p.error('Invalid counts')
    if len(set(a.families))!=len(a.families): p.error('Duplicate family')
    torch.set_num_threads(1)
    preserved={}
    # Verify the uploaded chains before copying or extending them.
    for family in a.families:
        previous=None
        for r in range(1,a.from_round+1):
            checkpoint=a.source/family/f'round-{r}'/'velocity.pt'
            _,ck=load_ve_reflow(checkpoint)
            if ck['source_family']!=family or ck['reflow_round']!=r: raise ValueError('Wrong source round/family')
            if previous and ck['teacher_sha256']!=sha(previous): raise ValueError('Source teacher hash mismatch')
            previous=checkpoint
            preserved[str(checkpoint)]=sha(checkpoint)
    a.output.mkdir(parents=True)
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    settings.update(train_pairs=65536,validation_pairs=8192,batch_size=512,lr=.0003,
                    lr_schedule='cosine decay to 0.1x',init='fresh',device='cpu',threads=1,
                    preserved_source_sha256=preserved,
                    note='Same uploaded training protocol; continue each family from its own last round.')
    (a.output/'experiment.json').write_text(json.dumps(settings,indent=2)+'\n')
    for family in a.families:
        for r in range(1,a.from_round+1):
            shutil.copytree(a.source/family/f'round-{r}',a.output/family/f'round-{r}')
        path=a.output/family/f'round-{a.from_round}'/'velocity.pt'
        teacher,ck=load_ve_reflow(path)
        for r in range(a.from_round+1,a.rounds+1):
            output=a.output/family/f'round-{r}';output.mkdir(parents=True)
            checkpoint=output/'velocity.pt';began=time.monotonic();seed=20261210+r*10
            rng=torch.Generator().manual_seed(seed)
            c=sample_conditions(73728,teacher.domain,rng)
            z=teacher.prior_std*torch.randn(len(c),1,generator=rng)
            y=endpoints(teacher,z,c,1.,a.teacher_steps)
            refined=endpoints(teacher,z[-512:],c[-512:],1.,2*a.teacher_steps)
            error=(refined-y[-512:]).abs()
            mae=error.mean().item()
            if mae>.01: raise RuntimeError(f'Teacher integration error {mae}')
            train=(z[:65536],y[:65536],c[:65536]);valpairs=(z[65536:],y[65536:],c[65536:])
            torch.save(dict(train_z=train[0],train_y=train[1],train_condition=train[2],
                            validation_z=valpairs[0],validation_y=valpairs[1],validation_condition=valpairs[2]),output/'pairs.pt')
            torch.manual_seed(seed)
            model=VEReflowVelocity(teacher.domain,teacher.architecture,teacher.prior_std)
            opt=torch.optim.Adam(model.parameters(),lr=.0003)
            val=batch(valpairs,8192,rng,'cpu')
            with torch.no_grad(): initial=loss(model,val).item()
            print(f'{family} round {r}: pairs ready; integration MAE={mae:.6g}',flush=True)
            history=[]
            with (output/'loss.csv').open('w',newline='') as f:
                writer=csv.writer(f);writer.writerow(['step','train_normalized_mse','validation_normalized_mse']);writer.writerow([0,'',initial])
                for step in range(1,a.steps+1):
                    lr=.0003*(.1+.9*.5*(1+math.cos(math.pi*(step-1)/a.steps)))
                    for group in opt.param_groups: group['lr']=lr
                    value=loss(model,batch(train,512,rng,'cpu'))
                    if not torch.isfinite(value): raise RuntimeError('Nonfinite loss')
                    opt.zero_grad(set_to_none=True);value.backward();opt.step()
                    if step%5000==0 or step==a.steps:
                        with torch.no_grad(): v=loss(model,val).item()
                        history.append([step,v]);writer.writerow([step,value.item(),v]);f.flush()
                        print(f'{family} round {r}: {step}/{a.steps}; validation={v:.7f}',flush=True)
            with torch.no_grad(): final=loss(model,val).item()
            metadata=dict(format_version=1,model_type='conditional_ve_reflow',source_family=family,
                          reflow_round=r,prior_std=teacher.prior_std,condition_domain=teacher.domain.to_dict(),
                          architecture=teacher.architecture,steps=a.steps,teacher_checkpoint=str(path.resolve()),
                          teacher_sha256=sha(path),teacher_time_end=1.,teacher_steps=a.teacher_steps,
                          teacher_integration_mae=mae,teacher_integration_max_error=error.max().item(),
                          train_pairs=65536,validation_pairs=8192,seed=seed,batch_size=512,lr=.0003,
                          lr_schedule='cosine decay to 0.1x',init='fresh',device='cpu',
                          loss='normalized paired linear velocity MSE',initial_normalized_mse=initial,
                          final_normalized_mse=final,history=history,seconds=time.monotonic()-began)
            torch.save(dict(**metadata,velocity_state_dict=model.state_dict()),checkpoint)
            (output/'summary.json').write_text(json.dumps(metadata,indent=2)+'\n')
            teacher=model.eval();path=checkpoint
            print(f'Saved {checkpoint} ({metadata["seconds"]:.1f}s)',flush=True)
    for path,expected in preserved.items():
        if sha(Path(path))!=expected: raise RuntimeError('Source checkpoint changed')
    print('All requested rounds complete; source checkpoints unchanged.',flush=True)


if __name__=='__main__': main()
