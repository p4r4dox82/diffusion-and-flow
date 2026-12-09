# Fixed-distribution Reflow: three rounds

Teacher: `training-runs/conditional-baseline/cosine/model.pt`.
Fixed means: (-2.2, 2.7); variances: (0.16, 0.81); weights: (0.65, 0.35).

The fixed teacher is an algebraic reduction of the conditional network: the normalized constant condition features are absorbed into the first-layer bias. No teacher retraining is involved. The maximum checked output difference was 2.38e-6.

Each round generates fresh train/validation source particles and deterministic endpoint pairs from the immediately preceding teacher, using 512-step Heun on [0,1]. Students learn LINEAR interpolation with target velocity y-z, even though the original teacher was trained on cosine paths. The teacher's intermediate cosine path is not a student target.

Per round: 10,000 Adam updates, lr 0.0003, batch 512, 16,384 train pairs, 4,096 validation pairs; teacher initialization; width 96, depth 3. CPU, one thread. Training seeds: 2126, 2226, 2326.

Evaluation: identical 4,096 unseen source particles, seed 31415, and identical independent target samples for every round. Dense reference: 512-step Heun; a 1,024-step refinement gives paired differences below 6.4e-6. Euler budgets: 1,2,4,8,16,32 evaluations.

| Model | Chord MSE | One-step MAE to own dense | One-step target W1 | Dense target W1 |
|---|---:|---:|---:|---:|
| Original teacher | 0.0462788 | 1.32147 | 1.38346 | 0.133712 |
| Reflow 1 | 1.80859e-6 | 0.0359552 | 0.138543 | 0.135133 |
| Reflow 2 | 5.87096e-7 | 0.0165732 | 0.138333 | 0.136094 |
| Reflow 3 | 2.42942e-7 | 0.0121707 | 0.137665 | 0.138056 |

Reflow greatly improves straightness and few-step integration. It does not correct the teacher's distribution error; dense target W1 slightly increases. In this one-dimensional deterministic ODE problem the exact transport is monotone, so large changes after the first round are not required. Finite model/training errors can accumulate.

Files: `rounds_comparison.png` (trajectories/dense/one-step), `metrics_comparison.png`, `report.json`, metric CSVs, `samples.npz`; each `round-N` contains checkpoint, endpoint pairs, config, loss history, summary. Existing baseline outputs are untouched.

Reproduce from the project root, using a fresh output directory:

```bat
conda activate diffusion-flow
python -m training.run_fixed_reflow --output training-runs/conditional-reflow-custom-3rounds-repeat
```
