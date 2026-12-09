"""Small time-conditioned fields with noise and velocity output heads."""
import math
import torch
from torch import nn


class ScalarField(nn.Module):
    def __init__(self, width=64, depth=3, time_frequencies=4):
        super().__init__()
        if min(width, depth) < 1 or time_frequencies < 0:
            raise ValueError('invalid network dimensions')
        self.architecture = dict(width=width, depth=depth, time_frequencies=time_frequencies)
        self.register_buffer('frequencies', 2. ** torch.arange(time_frequencies))
        layers = []
        inputs = 2 + 2 * time_frequencies  # x, t, sin(t), cos(t)
        for _ in range(depth):
            layers.extend([nn.Linear(inputs, width), nn.SiLU()])
            inputs = width
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        if x.ndim != 2 or x.shape[1] != 1 or t.shape != x.shape:
            raise ValueError('x and t must both have shape [N, 1]')
        phase = 2 * math.pi * t * self.frequencies
        return self.net(torch.cat([x, t, phase.sin(), phase.cos()], dim=-1))


class ScoreModel(nn.Module):
    """Noise parameterization: score = -predicted_noise / (1-t), t < 1."""
    def __init__(self, **architecture):
        super().__init__()
        self.noise_field = ScalarField(**architecture)

    def predict_noise(self, x, t):
        return self.noise_field(x, t)

    def forward(self, x, t):
        if torch.any((t < 0) | (t >= 1)):
            raise ValueError('score conversion requires 0 <= t < 1')
        return -self.predict_noise(x, t) / (1 - t)


def load_models(path, device='cpu'):
    """Load only checkpoints produced by this project; return eval models + metadata."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt.get('format_version') != 1 or ckpt.get('schedule') != 'linear_noise_to_data':
        raise ValueError('unsupported checkpoint format or schedule')
    score = ScoreModel(**ckpt['architecture']).to(device)
    velocity = ScalarField(**ckpt['architecture']).to(device)
    score.load_state_dict(ckpt['score_state_dict'])
    velocity.load_state_dict(ckpt['velocity_state_dict'])
    return score.eval(), velocity.eval(), ckpt
