"""Generate three sets of trajectories from a paired training checkpoint."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import numpy as np
import torch
from .data import MixtureConfig, sample_target
from .models import load_models


METHODS = ('reverse_sde', 'probability_flow_ode', 'flow_matching_ode')


def empirical_w1(a, b):
    """Exact W1 between equal-size, equally weighted 1D empirical distributions."""
    a, b = np.asarray(a).reshape(-1), np.asarray(b).reshape(-1)
    if a.size != b.size or not a.size:
        raise ValueError('W1 inputs must have equal nonzero size')
    return float(np.mean(np.abs(np.sort(a) - np.sort(b))))


def time_grid(start, end, steps, spacing='logit'):
    if not (0 < start < end < 1) or steps < 1:
        raise ValueError('require 0 < start < end < 1 and steps >= 1')
    if spacing == 'linear':
        return np.linspace(start, end, steps + 1)
    if spacing != 'logit':
        raise ValueError('unknown grid spacing')
    logits = np.linspace(math.log(start / (1-start)), math.log(end / (1-end)), steps + 1)
    times = 1 / (1 + np.exp(-logits))
    times[0], times[-1] = start, end
    return times


@torch.inference_mode()
def simulate(score, velocity, initial, times, trace_indices, noise_seed=2027,
             eta=1., ode_solver='heun'):
    """CPU integration, shared initial particles; no analytical marginal evaluation."""
    if ode_solver not in ('euler', 'heun') or not math.isfinite(eta) or eta < 0:
        raise ValueError('invalid solver or eta')
    if initial.device.type != 'cpu' or initial.ndim != 2 or initial.shape[1] != 1:
        raise ValueError('initial must be a CPU tensor with shape [N,1]')
    times = np.asarray(times)
    if times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times)) or not np.all(np.diff(times) > 0) or not (0 < times[0] < times[-1] < 1):
        raise ValueError('times must increase strictly inside (0,1)')
    rng = torch.Generator().manual_seed(noise_seed)
    states = [initial.clone() for _ in METHODS]
    paths = np.empty((3, len(times), len(trace_indices)), dtype=np.float32)
    paths[:, 0, :] = initial[trace_indices, 0].numpy()[None, :]

    def field(x, time, mode):
        t = torch.full_like(x, float(time))
        if mode == 'flow_matching_ode':
            return velocity(x, t)
        # Algebraically x/t + (1-t)*score/t; avoids division by (1-t).
        return (x - score.predict_noise(x, t)) / t

    for i, (t, next_t) in enumerate(zip(times[:-1], times[1:]), start=1):
        dt = float(next_t - t)
        x = states[0]
        time = torch.full_like(x, float(t))
        drift = (x - (1 + eta**2) * score.predict_noise(x, time)) / time
        states[0] = x + dt * drift + eta * math.sqrt(2 * (1-t) / t * dt) * torch.randn(x.shape, generator=rng)
        for k, mode in enumerate(METHODS[1:], start=1):
            x = states[k]
            v = field(x, t, mode)
            proposal = x + dt * v
            states[k] = proposal if ode_solver == 'euler' else x + .5 * dt * (v + field(proposal, next_t, mode))
        for k, x in enumerate(states):
            if not torch.isfinite(x).all():
                raise FloatingPointError(f'{METHODS[k]} diverged at t={next_t}; no values were clipped')
            paths[k, i] = x[trace_indices, 0].numpy()
    return np.stack([x[:, 0].numpy() for x in states]), paths


def save_plot(output, times, paths, final, target, config, metrics, settings, show=False):
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    labels = ['Reverse SDE', 'Probability Flow ODE', 'Flow Matching ODE']
    colors = ['#b64d45', '#366ead', '#7a53a6']
    if settings['eta'] != 1:
        labels[0] = f"Score SDE family (eta={settings['eta']:g})"
    fig, axes = plt.subplots(3, 2, figsize=(14, 11), sharex='col', sharey='col',
                             gridspec_kw={'width_ratios': [1.6, 1]}, layout='constrained')
    all_values = np.concatenate([paths.ravel(), final.ravel(), target.ravel()])
    lo, hi = float(all_values.min()), float(all_values.max())
    margin = max((hi-lo)*.04, .1)
    lo -= margin; hi += margin
    bins = np.linspace(lo, hi, settings['bins'] + 1)
    grid = np.linspace(lo, hi, 1200)
    density = sum(w * np.exp(-.5*((grid-m)/s)**2)/(s*np.sqrt(2*np.pi))
                  for m,s,w in zip(config.means,config.stds,config.weights))
    initial_values = paths[0,0]
    norm = Normalize(vmin=float(initial_values.min()), vmax=float(initial_values.max()) + 1e-9)
    cmap = plt.get_cmap('viridis')
    for i, (name, label, color) in enumerate(zip(METHODS, labels, colors)):
        ax, hist = axes[i]
        for j in range(paths.shape[-1]):
            ax.plot(times, paths[i,:,j], color=cmap(norm(initial_values[j])), lw=.85, alpha=.8)
        ax.set(title=label, ylabel='Particle position x', ylim=(lo,hi))
        ax.grid(alpha=.18)
        hist.hist(target, bins=bins, density=True, color='#c6cbd3', alpha=.5, label='Target samples')
        hist.hist(final[i], bins=bins, density=True, histtype='step', linewidth=1.8,
                  color=color, label='Generated samples')
        hist.plot(grid,density,'k--',lw=1.2,label='Target density (t=1)')
        hist.set(title=f'Final histogram | empirical W1 = {metrics[name]["target_w1"]:.3f}',
                 ylabel='Density', xlim=(lo,hi))
        hist.grid(alpha=.18)
        if i == 0:
            hist.legend(fontsize=9)
    axes[-1,0].set_xlabel('Generation time t (noise to data)')
    axes[-1,1].set_xlabel('Particle position x')
    fig.colorbar(ScalarMappable(norm=norm,cmap=cmap), ax=axes[:,0],
                 label='Initial particle position (same colors and IDs in all rows)', shrink=.65)
    fig.suptitle(f'{settings["preset"]} | N={len(target)}, steps={settings["steps"]}, '
                 f'eta={settings["eta"]:g}, ODE={settings["ode_solver"]}\n'
                 f'Gaussian initialized at t={times[0]:g}; stopped at t={times[-1]:g}. '
                 'Endpoint truncation is approximate. No intermediate density used.', fontsize=12)
    fig.savefig(output/'comparison.png',dpi=160)
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--particles', type=int, default=4096)
    parser.add_argument('--steps', type=int, default=512)
    parser.add_argument('--traces', type=int, default=32)
    parser.add_argument('--bins', type=int, default=80)
    parser.add_argument('--seed', type=int, default=31415)
    parser.add_argument('--noise-seed', type=int, default=27182)
    parser.add_argument('--eta', type=float, default=1.)
    parser.add_argument('--time-epsilon', type=float, default=.01)
    parser.add_argument('--grid', choices=['linear','logit'], default='logit')
    parser.add_argument('--ode-solver', choices=['euler','heun'], default='heun')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--show', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if min(args.particles,args.steps,args.traces,args.bins,args.threads) < 1 or args.traces > args.particles:
        parser.error('counts must be positive and traces <= particles')
    if not 0 < args.time_epsilon < .5 or not math.isfinite(args.eta) or args.eta < 0:
        parser.error('require 0 < time-epsilon < .5 and finite eta >= 0')
    output = args.output or Path('training-runs')/'samples'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if output.exists():
        parser.error('output already exists; choose a new directory')
    torch.set_num_threads(args.threads)
    score, velocity, ckpt = load_models(args.checkpoint, device='cpu')
    if args.time_epsilon < ckpt['time_epsilon']:
        parser.error('time-epsilon must be >= checkpoint training time_epsilon')
    config = MixtureConfig(**ckpt['mixture'])
    initial = torch.randn(args.particles,1,generator=torch.Generator().manual_seed(args.seed))
    target,_ = sample_target(config,args.particles,torch.Generator().manual_seed(args.seed+1))
    target2,_ = sample_target(config,args.particles,torch.Generator().manual_seed(args.seed+2))
    # Representative deterministic ranks, selected independently of generated outcomes.
    order = initial[:,0].argsort()
    ranks = torch.linspace(0,args.particles-1,args.traces).round().long()
    ids = order[ranks]
    times = time_grid(args.time_epsilon,1-args.time_epsilon,args.steps,args.grid)
    final, paths = simulate(score,velocity,initial,times,ids,args.noise_seed,args.eta,args.ode_solver)
    target = target[:,0].numpy()
    metrics = {name: dict(target_w1=empirical_w1(final[i],target),
                          mean=float(final[i].mean()),std=float(final[i].std()))
               for i,name in enumerate(METHODS)}
    settings = dict(checkpoint=str(args.checkpoint.resolve()),preset=ckpt['preset'],
                    training_steps=ckpt['steps'], mixture=config.to_dict(),
                    particles=args.particles,steps=args.steps,traces=args.traces,bins=args.bins,
                    seed=args.seed,noise_seed=args.noise_seed,eta=args.eta,
                    ode_solver=args.ode_solver,sde_solver='euler_maruyama',grid=args.grid,
                    time_start=float(times[0]),time_end=float(times[-1]),
                    initialization='N(0,1) at positive time; approximate',
                    threads=args.threads,device='cpu')
    report = dict(settings=settings,metrics=metrics,
                  target_sample_baseline_w1=empirical_w1(target,target2.numpy()),
                  ode_pair_w1=empirical_w1(final[1],final[2]),
                  notes=['W1 compares empirical samples, not exact densities.',
                         'Finite learned models need not produce matching marginals.',
                         'eta=1 is reverse SDE; other eta values change both drift and diffusion.',
                         'Same initial points need not reach the same target points.',
                         'All plotted samples use common full-range axes; no particle clipping.'])
    output.mkdir(parents=True)
    np.savez_compressed(output/'samples.npz',times=times,initial=initial[:,0].numpy(),
                        target=target,trace_indices=ids.numpy(),trajectories=paths,
                        final=final,methods=np.array(METHODS))
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    save_plot(output,times,paths,final,target,config,metrics,settings,args.show)
    print(json.dumps(metrics,indent=2))
    print(f'Target-vs-target sample baseline W1: {report["target_sample_baseline_w1"]:.4f}')
    print(f'Saved comparison.png, samples.npz, report.json to {output}')


if __name__ == '__main__':
    main()
