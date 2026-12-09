"""Optional fixed endpoint sets for visualization and independent evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .data import add_mixture_arguments, sample_target, selected_mixtures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_mixture_arguments(parser)
    parser.add_argument('--count', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != '.npz':
        parser.error('--output must end in .npz')
    if args.output.exists():
        parser.error('output already exists; choose a new filename')
    try:
        name, config = next(iter(selected_mixtures(args).items()))
        if args.count < 1:
            raise ValueError('--count must be positive')
    except ValueError as e:
        parser.error(str(e))
    generator = torch.Generator().manual_seed(args.seed)
    target, labels = sample_target(config, args.count, generator)
    prior = torch.randn(args.count, 1, generator=generator)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(preset=name, mixture=config.to_dict(), seed=args.seed,
                    prior='N(0,1)', independent_endpoints=True)
    np.savez_compressed(args.output, prior=prior.numpy(), target=target.numpy(),
                        component=labels.numpy(), metadata=json.dumps(metadata))
    print(f'Saved {args.count} independent endpoint samples to {args.output}')


if __name__ == '__main__':
    main()
