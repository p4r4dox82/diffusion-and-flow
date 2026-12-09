# Cosine FM conditional Reflow: rounds 0-10

This extends the newly uploaded conditional chain in `training-runs/reflow-paths-web/cosine`, not the earlier fixed-distribution-only experiment. Uploaded rounds 1-3 are copied byte for byte. Rounds 4-10 are newly trained using the same full condition domain and uploaded protocol. Each round uses the immediately preceding round as its frozen teacher.

Original teacher: `training-runs/conditional-baseline/cosine/model.pt`. Students use linear endpoint interpolation; the browser's optional Cos-Sin time progression is a separate time reparameterization and is not applied in these evaluations.

Training per new round: 65,536 train pairs, 8,192 validation pairs, Heun 320 teacher integration with 640-step refinement on 512 held-out endpoints; 20,000 updates, batch 512, width 96, depth 3, fresh student initialization, Adam lr 0.0003 with cosine decay to 0.1x. CPU, one thread. Each round saves endpoint pairs, loss history, summary, and velocity checkpoint. All original source checkpoint hashes were verified unchanged.

Evaluation uses 2,048 identical unseen initial particles per condition, seed 31415, Heun 320 dense reference, 640-step refinement on 512 particles, and Euler budgets 1/2/4/8/16/32. Two cases: custom (means -2.2,2.7; variances .16,.81; weights .65,.35) and separated (means -3,3; variances .25,.25; weights .5,.5). Reported empirical W1 uses the same independent target samples across rounds and should not be treated as population W1.

## Custom condition results

| Round | Chord MSE | One-step MAE to own dense | Dense target W1 | One-step target W1 |
|---|---:|---:|---:|---:|
| Teacher | .0461618 | 1.30372 | .138402 | 1.34456 |
| 1 | .000410041 | .226378 | .176678 | .305187 |
| 2 | .000231397 | .169256 | .186927 | .269329 |
| 3 | .000302747 | .161117 | .232879 | .317587 |
| 5 | .000144656 | .149392 | .264691 | .351941 |
| 10 | .0000238723 | .102881 | .360673 | .383010 |

Paths become substantially straighter and one-step integration approaches each model's own dense solution. However, the dense endpoints progressively drift from the original teacher and actual target: increased Reflow count does not improve target fidelity in this run. The separated case also worsens (dense target W1 .18445 -> .41951). The custom one-step target W1 is best at round 2 among these evaluated rounds. These observations apply to this chain and seed, not all Reflow models.

## Files

- `cosine/round-1` through `round-10`: checkpoints and per-round artifacts.
- `comparisons/custom` and `comparisons/separated`: report JSON, metrics CSVs, numerical samples/trajectories, `selected_rounds.png` (0,1,3,5,10), `all_rounds.png` (0-10), and `metrics_comparison.png`.
- `experiment.json`: settings and original source hashes.

## Reproduce

Use fresh destination directories:

```bat
conda activate diffusion-flow
python -m training.extend_reflow_paths --families cosine --output training-runs/reflow-paths-cosine-10rounds-repeat
python -m training.evaluate_reflow_chain --root training-runs/reflow-paths-cosine-10rounds-repeat --output training-runs/reflow-paths-cosine-10rounds-repeat/comparisons
```
