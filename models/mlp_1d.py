import torch
import torch.nn as nn
from . import get_sigmas


class MLP1D(nn.Module):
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
        h = self.input_layer(x)
        h = self.act(h)

        for layer in self.hidden_layers:
            h = layer(h)
            h = self.act(h)

        score = self.output_layer(h)

        used_sigmas = self.sigmas[y].view(x.shape[0], *([1] * (score.dim() - 1)))
        score = score / used_sigmas

        return score
