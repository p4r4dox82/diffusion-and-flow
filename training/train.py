"""Train paired noise/score and velocity networks on identical linear interpolants."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import torch
from .data import add_mixture_arguments, conditional_batch, selected_mixtures
from .models import ScalarField, ScoreModel


@torch.no_grad()
def evaluate(score, velocity, batch):
    x, t, noise, u = batch
    return dict(noise_mse=((score.predict_noise(x, t) - noise) ** 2).mean().item(),
                velocity_mse=((velocity(x, t) - u) ** 2).mean().item())


def train_one(name, config, args, output, device):
    torch.manual_seed(args.seed)
    architecture = dict(width=args.width, depth=args.depth, time_frequencies=4)
    score = ScoreModel(**architecture).to(device)
    velocity = ScalarField(**architecture).to(device)
    score_opt = torch.optim.Adam(score.parameters(), lr=args.lr)
    velocity_opt = torch.optim.Adam(velocity.parameters(), lr=args.lr)
    train_rng = torch.Generator().manual_seed(args.seed + 1)
    val_rng = torch.Generator().manual_seed(args.seed + 2)
    val = conditional_batch(config, args.validation_size, val_rng, args.time_epsilon, device)
    initial = evaluate(score, velocity, val)
    output.mkdir(parents=True)
    settings = dict(preset=name, mixture=config.to_dict(), architecture=architecture,
                    schedule='linear_noise_to_data', seed=args.seed, steps=args.steps,
                    batch_size=args.batch_size, lr=args.lr, time_epsilon=args.time_epsilon,
                    validation_size=args.validation_size, device=str(device),
                    torch_version=str(torch.__version__), threads=args.threads,
                    score_parameterization='noise',
                    score_loss='E[(epsilon_theta(x_t,t)-epsilon)^2]',
                    velocity_loss='E[(v_phi(x_t,t)-(y-epsilon))^2]')
    (output / 'config.json').write_text(json.dumps(settings, indent=2) + '\n')
    print(f'[{name}] initial {initial}', flush=True)
    with (output / 'loss.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['step', 'train_noise_mse', 'train_velocity_mse',
                                               'val_noise_mse', 'val_velocity_mse'])
        writer.writeheader()
        writer.writerow(dict(step=0, val_noise_mse=initial['noise_mse'],
                             val_velocity_mse=initial['velocity_mse']))
        for step in range(1, args.steps + 1):
            score.train(); velocity.train()
            x, t, noise, u = conditional_batch(config, args.batch_size, train_rng,
                                              args.time_epsilon, device)
            noise_loss = ((score.predict_noise(x, t) - noise) ** 2).mean()
            velocity_loss = ((velocity(x, t) - u) ** 2).mean()
            if not math.isfinite(noise_loss.item() + velocity_loss.item()):
                raise FloatingPointError(f'non-finite loss at step {step}')
            score_opt.zero_grad(set_to_none=True)
            velocity_opt.zero_grad(set_to_none=True)
            (noise_loss + velocity_loss).backward()  # independent parameters, equal batch
            score_opt.step(); velocity_opt.step()
            if step % args.log_every == 0 or step == args.steps:
                score.eval(); velocity.eval()
                metrics = evaluate(score, velocity, val)
                writer.writerow(dict(step=step, train_noise_mse=noise_loss.item(),
                                     train_velocity_mse=velocity_loss.item(),
                                     val_noise_mse=metrics['noise_mse'],
                                     val_velocity_mse=metrics['velocity_mse']))
                f.flush()
                print(f'[{name}] {step}/{args.steps} validation {metrics}', flush=True)
    score.eval(); velocity.eval()
    final = evaluate(score, velocity, val)
    torch.save(dict(format_version=1, **settings,
                    score_state_dict={k: v.detach().cpu() for k, v in score.state_dict().items()},
                    velocity_state_dict={k: v.detach().cpu() for k, v in velocity.state_dict().items()}),
               output / 'models.pt')
    (output / 'summary.json').write_text(json.dumps(dict(initial=initial, final=final), indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_mixture_arguments(parser, allow_all=True)
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--validation-size', type=int, default=8192)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--depth', type=int, default=3)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--time-epsilon', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--log-every', type=int, default=250)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        configs = selected_mixtures(args)
        for key in ['steps', 'batch_size', 'validation_size', 'width', 'depth', 'log_every', 'threads']:
            if getattr(args, key) < 1:
                raise ValueError(f'{key} must be positive')
        if not math.isfinite(args.lr) or args.lr <= 0 or not 0 < args.time_epsilon < .5:
            raise ValueError('require finite lr > 0 and 0 < time-epsilon < 0.5')
    except ValueError as e:
        parser.error(str(e))
    output = args.output or Path('training-runs') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if output.exists():
        parser.error('output already exists; choose a new directory')
    cuda = torch.cuda.is_available()
    device = args.device
    if device == 'auto':
        device = 'cuda' if cuda else ('mps' if torch.backends.mps.is_available() else 'cpu')
    if device == 'cuda' and not cuda:
        parser.error('CUDA is unavailable')
    if device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is unavailable')
    torch.set_num_threads(args.threads)
    print(f'Device: {device}; CUDA available: {cuda}', flush=True)
    for name, config in configs.items():
        train_one(name, config, args, output / name, torch.device(device))
    print(f'Saved runs to {output}', flush=True)


if __name__ == '__main__':
    main()
