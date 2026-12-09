# Linear FM / VP-path FM / VE-path FM: Reflow through round 10

Uploaded conditional rounds 1-3 are preserved byte for byte. Newly trained rounds 4-10 use the immediately preceding round as teacher. Cosine FM results are unchanged.

All Reflow students use linear endpoint interpolation and retain the original condition domain. Evaluation uses LINEAR time progress (no Cos-Sin warp). VP/VE original teachers integrate u=0..0.999, with velocity scaled by 0.999 on common progress s=0..1. Students integrate t=0..1. VE keeps prior standard deviation approximately 20; Linear/VP use approximately 1.

Each new round: 65,536 train pairs, 8,192 validation pairs, Heun320 teacher endpoints, 640-step refinement check, 20,000 updates, batch512, width96/depth3, fresh student initialization, Adam lr0.0003 with cosine LR decay to 0.1x. The cosine learning-rate schedule does not change the linear interpolation path.

Comparison: 2,048 identical unseen standardized Gaussian draws across families, physical prior scaled per family; custom and separated conditions; seed31415; Heun320 dense and Heun640 refinement on 512 particles; Euler1/2/4/8/16/32.

| Family | Round | Chord MSE | Dense target W1 | One-step target W1 | One-step MAE to own dense |
|---|---:|---:|---:|---:|---:|
| linear | 0 | 0.0889429 | 0.117086 | 2.1173 | 2.13831 |
| linear | 3 | 0.000274155 | 0.227008 | 0.330342 | 0.165609 |
| linear | 10 | 2.24269e-05 | 0.352277 | 0.380828 | 0.0990569 |
| vp | 0 | 0.26253 | 0.149107 | 2.16135 | 2.13031 |
| vp | 3 | 0.000383618 | 0.233965 | 0.305554 | 0.18632 |
| vp | 10 | 4.50618e-05 | 0.38022 | 0.355304 | 0.112628 |
| ve | 0 | 60.5189 | 0.0790953 | 98.9702 | 102.568 |
| ve | 3 | 0.00121466 | 0.942052 | 0.932979 | 0.475271 |
| ve | 10 | 0.000528384 | 0.961749 | 1.54169 | 0.846846 |

Chord MSE measures time-position straightness relative to each model's own endpoint. It does not certify target fidelity. W1 is computed against finite target samples; a target-target baseline is included per report. Reflow can accumulate regression and teacher errors.

## Output directories

- `training-runs/reflow-paths-linear-10rounds-20261209`: checkpoints, endpoint pairs, loss logs; `comparisons/custom` and `comparisons/separated` contain full reports and selected/all-round trajectory/distribution figures.
- `training-runs/reflow-paths-vp-10rounds-20261209`: checkpoints, endpoint pairs, loss logs; `comparisons/custom` and `comparisons/separated` contain full reports and selected/all-round trajectory/distribution figures.
- `training-runs/reflow-paths-ve-10rounds-20261209`: checkpoints, endpoint pairs, loss logs; `comparisons/custom` and `comparisons/separated` contain full reports and selected/all-round trajectory/distribution figures.

## Reproduce

Use fresh output directories for each family:

```bat
python -m training.extend_reflow_paths --families linear --output training-runs/linear-repeat
python -m training.evaluate_reflow_chain --family linear --root training-runs/linear-repeat --output training-runs/linear-repeat/comparisons
```

Replace `linear` with `vp` or `ve` for the other chains.
