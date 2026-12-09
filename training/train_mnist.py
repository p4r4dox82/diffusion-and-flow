"""Unconditional MNIST DDPM: train, resume, sample, and export website assets.
Based on Ho et al. (2020), simplified epsilon-prediction objective.
"""
import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image


class Block(nn.Module):
    def __init__(self, incoming, outgoing, embedding):
        super().__init__()
        self.conv1 = nn.Conv2d(incoming, outgoing, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, outgoing)
        self.time = nn.Linear(embedding, outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, outgoing)
        self.skip = nn.Conv2d(incoming, outgoing, 1) if incoming != outgoing else nn.Identity()

    def forward(self, x, t):
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + self.time(t)[:, :, None, None]
        return F.silu(self.norm2(self.conv2(h)) + self.skip(x))


class UNet(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.embedding = width * 4
        self.time = nn.Sequential(nn.Linear(width, self.embedding), nn.SiLU(), nn.Linear(self.embedding, self.embedding))
        self.register_buffer('frequencies', torch.exp(-math.log(10000) * torch.arange(width // 2) / (width // 2 - 1)))
        self.down1 = Block(1, width, self.embedding)
        self.down2 = Block(width, width * 2, self.embedding)
        self.middle = Block(width * 2, width * 2, self.embedding)
        self.up2 = Block(width * 4, width, self.embedding)
        self.up1 = Block(width * 2, width, self.embedding)
        self.out = nn.Conv2d(width, 1, 1)

    def forward(self, x, t):
        angles = t.float()[:, None] * self.frequencies[None, :]
        emb = self.time(torch.cat((angles.sin(), angles.cos()), dim=1))
        a = self.down1(x, emb)
        b = self.down2(F.avg_pool2d(a, 2), emb)
        h = self.middle(F.avg_pool2d(b, 2), emb)
        h = self.up2(torch.cat((F.interpolate(h, size=b.shape[-2:], mode='nearest'), b), 1), emb)
        h = self.up1(torch.cat((F.interpolate(h, size=a.shape[-2:], mode='nearest'), a), 1), emb)
        return self.out(h)


class DDPM:
    def __init__(self, steps, device):
        self.steps = steps
        # Cosine alpha-bar schedule; indices 0..T-1 correspond to paper steps 1..T.
        t = torch.linspace(0, steps, steps + 1, device=device) / steps
        abar = torch.cos((t + .008) / 1.008 * math.pi / 2).square()
        abar = abar / abar[0]
        self.beta = (1 - abar[1:] / abar[:-1]).clamp(.0001, .999)
        self.alpha = 1 - self.beta
        self.abar = torch.cumprod(self.alpha, 0)
        previous = F.pad(self.abar[:-1], (1, 0), value=1)
        self.variance = self.beta * (1 - previous) / (1 - self.abar)
        self.coef1 = self.beta * previous.sqrt() / (1 - self.abar)
        self.coef2 = (1 - previous) * self.alpha.sqrt() / (1 - self.abar)

    def noisy(self, x, t, noise):
        a = self.abar[t, None, None, None]
        return a.sqrt() * x + (1 - a).sqrt() * noise

    @torch.inference_mode()
    def sample(self, model, count, device):
        model.eval()
        x = torch.randn(count, 1, 28, 28, device=device)
        snapshots = [(self.steps, x.cpu().clone())]
        milestones = {round(self.steps * f) for f in (.8, .6, .4, .2, 0)}
        for i in reversed(range(self.steps)):
            t = torch.full((count,), i, device=device, dtype=torch.long)
            eps = model(x, t)
            clean = ((x - (1 - self.abar[i]).sqrt() * eps) / self.abar[i].sqrt()).clamp(-1, 1)
            x = self.coef1[i] * clean + self.coef2[i] * x
            if i > 0:
                x = x + self.variance[i].sqrt() * torch.randn_like(x)
            if i in milestones:
                snapshots.append((i, x.cpu().clone()))
        return x.cpu(), snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=40, help='Total target epochs, including resumed epochs')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--ema-decay', type=float, default=.995)
    parser.add_argument('--preview-every', type=int, default=10, help='Save an unfiltered 64-sample preview every N epochs; 0 disables')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--samples', type=int, default=64)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--data-dir', type=Path, default=Path('training-runs/data'))
    parser.add_argument('--output', type=Path, default=Path('training-runs/mnist'))
    parser.add_argument('--export-dir', type=Path, default=Path('public/mnist'))
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--sample-only', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.samples, args.threads) < 1 or args.steps < 2 or args.width < 8 or args.width % 8:
        parser.error('Positive counts required; steps >= 2; width must be a positive multiple of 8.')
    if not 0 <= args.ema_decay < 1 or args.preview_every < 0 or args.lr <= 0:
        parser.error('Require 0 <= ema-decay < 1, preview-every >= 0, lr > 0')
    if args.sample_only and not args.resume:
        parser.error('--sample-only requires --resume')
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True) if args.resume else None
    if checkpoint:
        args.width, args.steps = checkpoint['width'], checkpoint['steps']
    model = UNet(args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    start, history, training_seed = 0, [], args.seed
    if checkpoint:
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start, history = checkpoint['epoch'], checkpoint['history']
        training_seed = checkpoint['seed']
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if checkpoint and 'ema' in checkpoint:
        ema.load_state_dict(checkpoint['ema'])
    decay = checkpoint.get('ema_decay', args.ema_decay) if checkpoint else args.ema_decay
    diffusion = DDPM(args.steps, device)
    args.output.mkdir(parents=True, exist_ok=True)
    args.export_dir.mkdir(parents=True, exist_ok=True)
    print(f'Device: {device}; parameters: {sum(p.numel() for p in model.parameters()):,}', flush=True)
    if not args.sample_only:
        dataset = datasets.MNIST(args.data_dir, train=True, download=True,
            transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize((.5,), (.5,))]))
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
        for epoch in range(start, args.epochs):
            began = time.monotonic()
            model.train()
            total = 0.
            for x, _ in loader:
                x = x.to(device)
                t = torch.randint(args.steps, (len(x),), device=device)
                noise = torch.randn_like(x)
                loss = F.mse_loss(model(diffusion.noisy(x, t, noise), t), noise)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                with torch.no_grad():
                    for averaged, current in zip(ema.parameters(), model.parameters()):
                        averaged.lerp_(current, 1 - decay)
                total += loss.item() * len(x)
            history.append({'epoch': epoch + 1, 'loss': total / len(dataset)})
            state = dict(model=model.state_dict(), ema=ema.state_dict(), ema_decay=decay, optimizer=optimizer.state_dict(), epoch=epoch + 1,
                         width=args.width, steps=args.steps, history=history, seed=training_seed)
            torch.save(state, args.output / 'latest.pt')
            print(f'Epoch {epoch+1}/{args.epochs}: loss={history[-1]["loss"]:.5f}, {time.monotonic()-began:.1f}s', flush=True)
            if args.preview_every and (epoch + 1) % args.preview_every == 0:
                preview, _ = diffusion.sample(ema, 64, device)
                save_image((preview + 1) / 2, args.output / f'preview-{epoch+1}.png', nrow=8)
    # Fixed sampling seed makes exports comparable between checkpoints.
    torch.manual_seed(args.seed)
    samples, snapshots = diffusion.sample(ema, args.samples, device)
    save_image((samples + 1) / 2, args.export_dir / 'samples.png', nrow=8)
    frames = []
    for n, (step, frame) in enumerate(snapshots):
        filename = f'reverse-{n}.png'
        save_image((frame[:16].clamp(-1, 1) + 1) / 2, args.export_dir / filename, nrow=8)
        frames.append({'step': step, 'image': filename})
    # Separate forward process on real held-out digits; never label as generated output.
    test = datasets.MNIST(args.data_dir, train=False, download=True, transform=transforms.ToTensor())
    reference = torch.stack([test[i][0] for i in range(64)])
    save_image(reference, args.export_dir / 'reference.png', nrow=8)
    real = reference[:16].to(device) * 2 - 1
    noise = torch.randn_like(real)
    forward = []
    for n, step in enumerate([0, args.steps // 4, args.steps // 2, 3 * args.steps // 4, args.steps]):
        image = real if step == 0 else diffusion.noisy(real, torch.full((16,), step - 1, device=device, dtype=torch.long), noise)
        filename = f'forward-{n}.png'
        save_image((image.clamp(-1, 1) + 1) / 2, args.export_dir / filename, nrow=8)
        forward.append({'step': step, 'image': filename})
    manifest = dict(model='Unconditional DDPM · small U-Net', dataset='MNIST', epochs=history[-1]['epoch'] if history else start,
                    trainingExamples=60000, steps=args.steps, seed=args.seed, trainingSeed=training_seed, samples=args.samples,
                    schedule='cosine', device=device, width=args.width, parameters=sum(p.numel() for p in model.parameters()), emaDecay=decay, history=history, generated='samples.png', reference='reference.png', reverse=frames, forward=forward)
    (args.export_dir / 'results.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Website assets exported to {args.export_dir}', flush=True)


if __name__ == '__main__':
    main()
