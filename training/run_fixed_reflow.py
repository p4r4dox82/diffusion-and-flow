"""Freeze one conditional FM distribution, run sequential Reflow, compare all rounds."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from .conditional import load_conditional, canonical_condition, mixture_from_condition
from .data import sample_target
from .evaluate_reflow import straightness
from .flow import load_flow, simulate_flow
from .models import ScalarField
from .sample import empirical_w1


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def freeze_teacher(checkpoint, condition, output):
    conditional, ckpt = load_conditional(checkpoint)
    if ckpt['kind'] not in ('linear', 'cosine'):
        raise ValueError('Teacher must be a conditional FM velocity model')
    if not conditional.domain.contains(condition):
        raise ValueError('Condition outside teacher training domain')
    model = ScalarField(**ckpt['architecture'])
    # Exact fixed-condition reduction: W_x x + W_c c + b -> W_x x + b_fixed.
    features = torch.cat([condition[:, :2], condition[:, 2:4].log(), condition[:, 4:]], 1)
    features = 2 * (features - conditional.condition_low) / (conditional.condition_high - conditional.condition_low) - 1
    state = {k: v.detach().clone() for k, v in conditional.state_dict().items()
             if k not in ('condition_low', 'condition_high')}
    state['net.0.weight'] = state['net.0.weight'][:, :-5].clone()
    state['net.0.bias'] += (conditional.net[0].weight[:, -5:] @ features[0]).detach()
    model.load_state_dict(state)
    model.eval()
    rng = torch.Generator().manual_seed(888)
    x = 5 * torch.randn(4096, 1, generator=rng)
    t = torch.rand(4096, 1, generator=rng)
    t[:2, 0] = torch.tensor([0., 1.])
    with torch.no_grad():
        expected, actual = conditional(x, t, condition), model(x, t)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    settings = dict(preset='conditional-custom-fixed', mixture=mixture_from_condition(condition).to_dict(),
                    architecture=ckpt['architecture'], path=ckpt['kind'],
                    schedule='trigonometric_noise_to_data' if ckpt['kind']=='cosine' else 'linear_noise_to_data',
                    steps=ckpt['steps'], reflow_round=0, condition=condition[0].tolist(),
                    source_conditional_checkpoint=str(checkpoint.resolve()),
                    source_conditional_sha256=digest(checkpoint),
                    fixed_condition_max_abs_error=float((actual-expected).abs().max()),
                    reduction='Absorb fixed normalized condition into first linear bias; no retraining')
    output.mkdir()
    write_json(output/'config.json', settings)
    torch.save(dict(format_version=3, model_type='flow_velocity', **settings,
                    velocity_state_dict=model.state_dict()), output/'velocity.pt')
    return output/'velocity.pt'


def compare(checkpoints, output, condition, args):
    config = mixture_from_condition(condition)
    rng = torch.Generator().manual_seed(args.eval_seed)
    z = torch.randn(args.particles, 1, generator=rng)
    target, _ = sample_target(config, args.particles, torch.Generator().manual_seed(args.eval_seed+1))
    target2, _ = sample_target(config, args.particles, torch.Generator().manual_seed(args.eval_seed+2))
    target, target2 = target[:, 0].numpy(), target2[:, 0].numpy()
    ids = z[:, 0].argsort()[torch.linspace(0, args.particles-1, 32).round().long()].numpy()
    times = np.linspace(0, 1, args.reference_steps+1)
    paths, finals, singles, dense_rows, few_rows, hashes = [], [], [], [], [], []
    counts = [1, 2, 4, 8, 16, 32]
    for round_id, checkpoint in enumerate(checkpoints):
        model, _ = load_flow(checkpoint)
        final, path, _ = simulate_flow(model, z, times, torch.arange(args.particles), 'heun')
        refined, _, _ = simulate_flow(model, z, np.linspace(0, 1, 2*args.reference_steps+1), [], 'heun')
        finals.append(final)
        paths.append(path[:, ids])
        hashes.append(dict(path=str(checkpoint.resolve()), sha256=digest(checkpoint)))
        dense_rows.append(dict(round=round_id, target_w1=empirical_w1(final, target),
                               paired_mae_to_original_teacher=float(np.abs(final-finals[0]).mean()),
                               reference_refinement_mae=float(np.abs(final-refined).mean()),
                               **straightness(path, times)))
        for count in counts:
            f, _, _ = simulate_flow(model, z, np.linspace(0, 1, count+1), [], 'euler')
            few_rows.append(dict(round=round_id, steps=count, nfe=count, target_w1=empirical_w1(f, target),
                                 mae_to_own_dense=float(np.abs(f-final).mean()),
                                 mae_to_original_teacher_dense=float(np.abs(f-finals[0]).mean())))
            if count == 1:
                singles.append(f)
        print(f'Evaluation round {round_id}: {dense_rows[-1]}', flush=True)
    report = dict(condition=condition[0].tolist(), mixture=config.to_dict(), checkpoints=hashes,
                  particles=args.particles, seed=args.eval_seed, reference_steps=args.reference_steps,
                  reference_solver='heun', dense=dense_rows, few_step=few_rows,
                  target_sample_baseline_w1=empirical_w1(target, target2),
                  notes=['Round 0 is the existing conditional teacher with exactly fixed condition.',
                         'Each Reflow round learns endpoints of the immediately preceding round.',
                         'Identical unseen source and target samples for every evaluation round.',
                         'Dense reference uses [0,1]; old conditional comparison also uses [0,1] for FM.',
                         'Reflow may accumulate teacher bias; lower few-step error need not lower target W1.',
                         'In one dimension deterministic ODE transport is monotone; later exact Reflow rounds may change little.',
                         'Empirical target-target W1 is a finite-sample reference, not a confidence interval.'])
    write_json(output/'report.json', report)
    for name, rows in [('dense_metrics', dense_rows), ('few_step_metrics', few_rows)]:
        with (output/f'{name}.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(output/'samples.npz', times=times, initial=z[:, 0].numpy(), target=target,
                        trace_indices=ids, trajectories=np.stack(paths), final=np.stack(finals),
                        one_step=np.stack(singles))
    draw(output, config, times, paths, finals, singles, target, report)
    return report


def draw(output, config, times, paths, finals, singles, target, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#64748b', '#2563eb', '#e87924', '#16966b']
    lower = min(target.min(), *(f.min() for f in finals), *(f.min() for f in singles)) - .3
    upper = max(target.max(), *(f.max() for f in finals), *(f.max() for f in singles)) + .3
    bins = np.linspace(lower, upper, 100)
    grid = np.linspace(lower, upper, 1200)
    density = sum(w*np.exp(-.5*((grid-m)/s)**2)/(s*np.sqrt(2*np.pi))
                  for w,m,s in zip(config.weights, config.means, config.stds))
    fig, axes = plt.subplots(len(paths), 3, figsize=(17, 3.1*len(paths)), layout='constrained')
    for i in range(len(paths)):
        label = 'Original conditional teacher' if i == 0 else f'Reflow {i}'
        for j in range(paths[i].shape[1]):
            axes[i,0].plot(times, paths[i][:,j], lw=.85, color=plt.cm.viridis(j/(paths[i].shape[1]-1)))
        axes[i,0].set(title=f'{label}: chord MSE {report["dense"][i]["chord_mse"]:.4g}',
                      xlabel='Generation time', ylabel='Position', ylim=(lower, upper))
        one = next(r for r in report['few_step'] if r['round']==i and r['steps']==1)
        for col, data, w1, title in [(1, finals[i], report['dense'][i]['target_w1'], 'Dense Heun'),
                                     (2, singles[i], one['target_w1'], 'One-step Euler')]:
            axes[i,col].hist(target, bins=bins, density=True, color='#cbd5e1', alpha=.5, label='Target samples')
            axes[i,col].hist(data, bins=bins, density=True, histtype='step', color=colors[i], lw=1.6, label=label)
            axes[i,col].plot(grid, density, 'k--', lw=1, label='Target density')
            axes[i,col].set(title=f'{title}: target W1 {w1:.4f}', xlabel='Position', ylabel='Density')
        axes[i,1].legend(fontsize=7)
    for ax in axes.ravel(): ax.grid(alpha=.15)
    fig.suptitle('Fixed mixture: means (-2.2, 2.7), variances (0.16, 0.81), weights (0.65, 0.35)\n'
                 'Same unseen particles across all rounds; Reflow inherits teacher endpoint errors', fontsize=12)
    fig.savefig(output/'rounds_comparison.png', dpi=155); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout='constrained')
    for i in range(len(paths)):
        rows = [r for r in report['few_step'] if r['round']==i]
        label = 'Teacher' if i==0 else f'Reflow {i}'
        axes[0].plot([r['steps'] for r in rows], [r['mae_to_own_dense'] for r in rows], '-o', color=colors[i], label=label)
        axes[1].plot([r['steps'] for r in rows], [r['target_w1'] for r in rows], '-o', color=colors[i], label=label)
    axes[0].set(xscale='log', yscale='log', xlabel='Euler steps / NFE', ylabel='Paired MAE to own dense endpoint', title='Few-step integration error')
    axes[1].set(xscale='log', xlabel='Euler steps / NFE', ylabel='Empirical W1 to target', title='Few-step distribution accuracy')
    axes[2].plot(range(len(paths)), [r['chord_mse'] for r in report['dense']], '-o', label='Chord MSE')
    axes[2].set(yscale='log', xticks=list(range(len(paths))), xlabel='Reflow round (0 = teacher)', ylabel='Chord MSE', title='Temporal straightness')
    for ax in axes: ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.savefig(output/'metrics_comparison.png', dpi=170); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher', type=Path, default=Path('training-runs/conditional-baseline/cosine/model.pt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--steps', type=int, default=10000)
    parser.add_argument('--teacher-steps', type=int, default=512)
    parser.add_argument('--reference-steps', type=int, default=512)
    parser.add_argument('--particles', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--eval-seed', type=int, default=31415)
    args = parser.parse_args()
    if args.output.exists(): parser.error('Output exists; choose a new directory')
    if min(args.rounds,args.steps,args.teacher_steps,args.reference_steps)<1 or args.particles<32:
        parser.error('Invalid counts')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    condition = canonical_condition([-2.2,2.7], [.16,.81], [.65,.35])
    write_json(args.output/'experiment.json', dict(**{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
               condition=condition[0].tolist(), batch_size=512, lr=.0003, train_pairs=16384,
               validation_pairs=4096, init='teacher', device='cpu', threads=1,
               pipeline='conditional cosine teacher -> fixed teacher -> sequential Reflow rounds'))
    original_hash = digest(args.teacher)
    checkpoints = [freeze_teacher(args.teacher, condition, args.output/'teacher-fixed')]
    for round_id in range(1,args.rounds+1):
        folder = args.output/f'round-{round_id}'
        subprocess.run([sys.executable, '-u', '-m', 'training.train_reflow', '--teacher', str(checkpoints[-1]),
                        '--steps', str(args.steps), '--teacher-steps', str(args.teacher_steps),
                        '--lr', '.0003', '--seed', str(args.seed+100*round_id),
                        '--log-every', '2000', '--output', str(folder)], check=True)
        checkpoints.append(folder/'velocity.pt')
    report = compare(checkpoints, args.output, condition, args)
    if digest(args.teacher)!=original_hash: raise RuntimeError('Original teacher changed')
    print('Completed all rounds; original conditional checkpoint unchanged.', flush=True)
    print(json.dumps(dict(dense=report['dense'], one_step=[r for r in report['few_step'] if r['steps']==1]), indent=2))


if __name__=='__main__': main()
