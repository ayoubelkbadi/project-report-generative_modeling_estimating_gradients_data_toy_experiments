import math

import torch
import torch.nn as nn
from . import get_sigmas


class MLP2D(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        self.input_dim = config.model.input_dim
        self.hidden_dim = config.model.hidden_dim
        self.output_dim = config.model.output_dim
        self.num_layers = config.model.num_layers
        self.num_classes = config.model.num_classes

        self.register_buffer("sigmas", get_sigmas(config))
        self.input_layer = nn.Linear(self.input_dim, self.hidden_dim)
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(self.hidden_dim, self.hidden_dim)
             for _ in range(self.num_layers - 2)]
        )
        self.output_layer = nn.Linear(self.hidden_dim, self.output_dim)
        self.act = nn.SiLU()

    def forward(self, x, y):
        if x.dim() > 2:
            x = x.view(x.shape[0], self.input_dim)

        h = self.input_layer(x)
        h = self.act(h)

        for layer in self.hidden_layers:
            h = layer(h)
            h = self.act(h)

        score = self.output_layer(h)

        used_sigmas = self.sigmas[y].view(score.shape[0], *([1] * (score.dim() - 1)))
        score = score / used_sigmas

        return score


def _sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    assert dim % 2 == 0, f"sigma_emb_dim must be even, got {dim}"
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / half
    )
    args = t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class MLP2D_Cond(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        self.input_dim = config.model.input_dim
        self.hidden_dim = config.model.hidden_dim
        self.output_dim = config.model.output_dim
        self.num_layers = config.model.num_layers
        self.num_classes = config.model.num_classes

        sigma_emb_dim = getattr(config.model, "sigma_emb_dim", 64)
        self.sigma_emb_dim = sigma_emb_dim

        self.register_buffer("sigmas", get_sigmas(config))
        self.input_layer = nn.Linear(self.input_dim + sigma_emb_dim, self.hidden_dim)
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(self.hidden_dim, self.hidden_dim)
             for _ in range(self.num_layers - 2)]
        )
        self.output_layer = nn.Linear(self.hidden_dim, self.output_dim)
        self.act = nn.SiLU()

    def forward(self, x, y):
        if x.dim() > 2:
            x = x.view(x.shape[0], self.input_dim)

        used_sigmas = self.sigmas[y]
        sigma_emb = _sinusoidal_embedding(
            used_sigmas.log(), self.sigma_emb_dim
        )
        h = torch.cat([x, sigma_emb], dim=-1)

        h = self.input_layer(h)
        h = self.act(h)

        for layer in self.hidden_layers:
            h = layer(h)
            h = self.act(h)

        score = self.output_layer(h)

        score = score / used_sigmas.view(score.shape[0], *([1] * (score.dim() - 1)))

        return score
