"""Summarize three completed conditional Reflow chains at linear time progression."""
import csv
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

families=['linear','vp','ve']
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--refresh',action='store_true',help='Refresh this experiment summary from unchanged evaluation reports')
args=p.parse_args()
out=Path('training-runs/reflow-linear-vp-ve-10rounds-summary-20261209')
out.mkdir(exist_ok=args.refresh)
all_reports={};table=[]
for family in families:
    root=Path(f'training-runs/reflow-paths-{family}-10rounds-20261209')
    exp=json.loads((root/'experiment.json').read_text())
    for path,expected in exp['preserved_source_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected
    for r in range(1,4):
        src=Path(f'training-runs/reflow-paths-web/{family}/round-{r}/velocity.pt')
        dst=root/family/f'round-{r}'/'velocity.pt'
        assert src.read_bytes()==dst.read_bytes()
    reports=json.loads((root/'comparisons/summary.json').read_text())
    all_reports[family]=reports
    for case,report in reports.items():
        assert len(report['dense'])==11 and len(report['few_step'])==66
        assert report['time_progression']=='linear'
        for row in report['dense']:
            one=next(x for x in report['few_step'] if x['round']==row['round'] and x['steps']==1)
            table.append(dict(family=family,case=case,round=row['round'],chord_mse=row['chord_mse'],
                              dense_target_w1=row['target_w1'],one_step_target_w1=one['target_w1'],
                              one_step_mae_to_own_dense=one['mae_to_own_dense'],
                              dense_mae_to_original_teacher=row['paired_mae_to_original_teacher'],
                              reference_refinement_mae=row['reference_refinement_mae']))
with (out/'metrics.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
(out/'summary.json').write_text(json.dumps(all_reports,indent=2)+'\n')
for case in ['custom','separated']:
    fig,axes=plt.subplots(3,3,figsize=(16,12),layout='constrained')
    for i,family in enumerate(families):
        report=all_reports[family][case];dense=report['dense'];few=report['few_step']
        one=[next(x for x in few if x['round']==r and x['steps']==1) for r in range(11)]
        rounds=list(range(11));ax=axes[i]
        ax[0].plot(rounds,[x['chord_mse'] for x in dense],'-o')
        ax[0].set(yscale='log',ylabel='Chord MSE',title=f'{family.upper()}: temporal straightness')
        ax[1].plot(rounds,[x['mae_to_own_dense'] for x in one],'-o',label='To own dense endpoint')
        ax[1].plot(rounds,[x['mae_to_original_teacher_dense'] for x in one],'-o',label='To original teacher endpoint')
        ax[1].set(yscale='log',ylabel='Paired MAE',title=f'{family.upper()}: one-step endpoint error')
        ax[1].legend(fontsize=7)
        ax[2].plot(rounds,[x['target_w1'] for x in dense],'-o',label='Dense Heun')
        ax[2].plot(rounds,[x['target_w1'] for x in one],'-o',label='One-step Euler')
        ax[2].set(yscale='log',ylabel='Empirical W1 to target (log scale)',title=f'{family.upper()}: distribution accuracy')
        ax[2].legend(fontsize=7)
        for a in ax:a.set(xlabel='Reflow round (0 = teacher)',xticks=rounds);a.grid(alpha=.2)
    fig.suptitle(f'{case} target | linear generation progress for all three teacher chains\n'
                 'Same standardized initial draws; VE retains its physical prior std ~20 (others ~1).',fontsize=12)
    fig.savefig(out/f'{case}_overview.png',dpi=155);plt.close(fig)
lines=['# Linear FM / VP-path FM / VE-path FM: Reflow through round 10','',
       'Uploaded conditional rounds 1-3 are preserved byte for byte. Newly trained rounds 4-10 use the immediately preceding round as teacher. Cosine FM results are unchanged.','',
       'All Reflow students use linear endpoint interpolation and retain the original condition domain. Evaluation uses LINEAR time progress (no Cos-Sin warp). VP/VE original teachers integrate u=0..0.999, with velocity scaled by 0.999 on common progress s=0..1. Students integrate t=0..1. VE keeps prior standard deviation approximately 20; Linear/VP use approximately 1.','',
       'Each new round: 65,536 train pairs, 8,192 validation pairs, Heun320 teacher endpoints, 640-step refinement check, 20,000 updates, batch512, width96/depth3, fresh student initialization, Adam lr0.0003 with cosine LR decay to 0.1x. The cosine learning-rate schedule does not change the linear interpolation path.','',
       'Comparison: 2,048 identical unseen standardized Gaussian draws across families, physical prior scaled per family; custom and separated conditions; seed31415; Heun320 dense and Heun640 refinement on 512 particles; Euler1/2/4/8/16/32.','',
       '| Family | Round | Chord MSE | Dense target W1 | One-step target W1 | One-step MAE to own dense |',
       '|---|---:|---:|---:|---:|---:|']
for row in table:
    if row['case']=='custom' and row['round'] in (0,3,10):
        lines.append(f'| {row["family"]} | {row["round"]} | {row["chord_mse"]:.6g} | {row["dense_target_w1"]:.6g} | {row["one_step_target_w1"]:.6g} | {row["one_step_mae_to_own_dense"]:.6g} |')
lines+=['','Chord MSE measures time-position straightness relative to each model\'s own endpoint. It does not certify target fidelity. W1 is computed against finite target samples; a target-target baseline is included per report. Reflow can accumulate regression and teacher errors.','',
        '## Output directories','']
for family in families:
    lines.append(f'- `training-runs/reflow-paths-{family}-10rounds-20261209`: checkpoints, endpoint pairs, loss logs; `comparisons/custom` and `comparisons/separated` contain full reports and selected/all-round trajectory/distribution figures.')
lines+=['','## Reproduce','','Use fresh output directories for each family:','','```bat',
        'python -m training.extend_reflow_paths --families linear --output training-runs/linear-repeat',
        'python -m training.evaluate_reflow_chain --family linear --root training-runs/linear-repeat --output training-runs/linear-repeat/comparisons',
        '```','','Replace `linear` with `vp` or `ve` for the other chains.']
(out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps([r for r in table if r['case']=='custom' and r['round'] in [0,3,10]],indent=2))
print('Verified source hashes, copied checkpoints, report completeness, and linear time progression for all three chains.')
