"""Endpoint sampling and linear conditional paths; no marginal density evaluation."""
from dataclasses import asdict, dataclass
import math
import torch


@dataclass(frozen=True)
class MixtureConfig:
    means: tuple[float, ...]
    stds: tuple[float, ...]
    weights: tuple[float, ...]

    def __post_init__(self):
        if not self.means or not (len(self.means) == len(self.stds) == len(self.weights)):
            raise ValueError('means, stds, weights must have the same nonzero length')
        if not all(math.isfinite(v) for seq in (self.means, self.stds, self.weights) for v in seq):
            raise ValueError('mixture parameters must be finite')
        if any(v <= 0 for v in self.stds):
            raise ValueError('standard deviations must be positive')
        if any(v < 0 for v in self.weights) or not math.isclose(sum(self.weights), 1., abs_tol=1e-6):
            raise ValueError('weights must be nonnegative and sum to one')

    def to_dict(self):
        return asdict(self)


PRESETS = {
    'close': MixtureConfig((-1., 1.), (.5, .5), (.5, .5)),
    'separated': MixtureConfig((-3., 3.), (.5, .5), (.5, .5)),
    'imbalanced': MixtureConfig((-3., 3.), (.5, .5), (.8, .2)),
}


def sample_target(config, count, generator):
    """Return target values [N, 1] and component IDs [N] on CPU."""
    if count < 1:
        raise ValueError('sample count must be positive')
    weights = torch.tensor(config.weights)
    labels = torch.multinomial(weights, count, replacement=True, generator=generator)
    means, stds = torch.tensor(config.means), torch.tensor(config.stds)
    y = means[labels] + stds[labels] * torch.randn(count, generator=generator)
    return y[:, None], labels


def conditional_batch(config, count, generator, time_epsilon=1e-3, device='cpu'):
    """Independent prior/target draws, with identical inputs for both objectives."""
    if not 0 < time_epsilon < .5:
        raise ValueError('time_epsilon must lie in (0, 0.5)')
    y, _ = sample_target(config, count, generator)
    noise = torch.randn(count, 1, generator=generator)
    t = time_epsilon + (1 - 2 * time_epsilon) * torch.rand(count, 1, generator=generator)
    x = (1 - t) * noise + t * y
    return tuple(v.to(device) for v in (x, t, noise, y - noise))


def add_mixture_arguments(parser, allow_all=False):
    parser.add_argument('--preset', choices=[*PRESETS, *(['all'] if allow_all else [])],
                        default='all' if allow_all else 'separated')
    parser.add_argument('--means', nargs='+', type=float)
    parser.add_argument('--stds', nargs='+', type=float)
    parser.add_argument('--weights', nargs='+', type=float)


def selected_mixtures(args):
    custom = (args.means, args.stds, args.weights)
    if any(v is not None for v in custom):
        if not all(v is not None for v in custom):
            raise ValueError('custom mixtures require --means, --stds and --weights together')
        return {'custom': MixtureConfig(*(tuple(v) for v in custom))}
    if args.preset == 'all':
        return PRESETS.copy()
    return {args.preset: PRESETS[args.preset]}
