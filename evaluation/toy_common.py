from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.student_mixture_2d import StudentMixture2D_Finite
from models import anneal_Langevin_dynamics, get_sigmas
from models.ema import EMAHelper
from models.mlp import MLP
from models.mlp_1d import MLP1D
from models.mlp_2d import MLP2D, MLP2D_Cond


def dict2namespace(d):
    ns = argparse.Namespace()
    for k, v in d.items():
        setattr(ns, k, dict2namespace(v) if isinstance(v, dict) else v)
    return ns


def load_config_safe(config_path: Path):
    with open(config_path, "r", encoding="utf-8") as f:
        content = f.read()
    content = re.sub(r"!!python/object:argparse\.Namespace\n", "", content)
    content = re.sub(r"!!python/object/apply:torch\.device\n", "", content)
    config = yaml.safe_load(content)
    return dict2namespace(config)


def strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if any(k.startswith("module.") for k in state_dict.keys()):
        return {k[len("module.") :]: v for k, v in state_dict.items()}
    return state_dict


def build_model(cfg) -> torch.nn.Module:
    ds = cfg.data.dataset
    if ds == "Uniform2D":
        return MLP(cfg)
    if ds == "Uniform1D":
        return MLP1D(cfg)
    if ds == "StudentMixture2D":
        if getattr(cfg.model, "sigma_embedding", False):
            return MLP2D_Cond(cfg)
        return MLP2D(cfg)
    raise ValueError(f"Unsupported toy dataset: {ds}")


def load_score_model(cfg, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    states = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(cfg).to(device)

    state_dict = states[0] if isinstance(states, (list, tuple)) else states
    model.load_state_dict(strip_module_prefix(state_dict), strict=True)

    if getattr(cfg.model, "ema", False) and isinstance(states, (list, tuple)) and len(states) > 4:
        ema = EMAHelper(mu=cfg.model.ema_rate)
        ema.register(model)
        ema.load_state_dict(states[-1])
        ema.ema(model)

    model.eval()
    return model


def get_student_mixture_params(cfg) -> tuple[torch.Tensor, torch.Tensor]:
    means = getattr(cfg.data, "means", None)
    if means is None:
        sep = getattr(cfg.data, "sep", None)
        if sep is not None:
            s = float(sep)
            means = [[0.0, 0.0], [s, s]]
        else:
            means = [[0.0, 0.0], [10.0, 10.0]]

    probs = getattr(cfg.data, "probs", None)
    if probs is None:
        rare_weight = getattr(cfg.data, "rare_weight", None)
        if rare_weight is not None:
            rw = float(rare_weight)
            probs = [rw, 1.0 - rw]
        else:
            probs = [0.2, 0.8]

    means_t = torch.as_tensor(means, dtype=torch.float32)
    if means_t.dim() != 2 or means_t.shape[1] != 2:
        raise ValueError(f"means must have shape (K, 2); got {tuple(means_t.shape)}")

    probs_t = torch.as_tensor(probs, dtype=torch.float32).view(-1)
    probs_t = probs_t / probs_t.sum().clamp_min(1e-12)
    if probs_t.numel() != means_t.shape[0]:
        raise ValueError(f"probs length must match means rows; got {probs_t.numel()} vs {means_t.shape[0]}")

    return means_t, probs_t


@torch.no_grad()
def sample_true(cfg, *, n_samples: int, seed: int) -> torch.Tensor:
    ds = cfg.data.dataset
    if ds == "Uniform1D":
        g = torch.Generator().manual_seed(seed)
        return torch.rand(n_samples, 1, generator=g)

    if ds == "Uniform2D":
        xmin = float(getattr(cfg.data, "xmin", 0.0))
        xmax = float(getattr(cfg.data, "xmax", 1.0))
        ymin = float(getattr(cfg.data, "ymin", 0.0))
        ymax = float(getattr(cfg.data, "ymax", 1.0))
        g = torch.Generator().manual_seed(seed)
        x = torch.rand(n_samples, 2, generator=g)
        x[:, 0] = x[:, 0] * (xmax - xmin) + xmin
        x[:, 1] = x[:, 1] * (ymax - ymin) + ymin
        return x

    if ds == "StudentMixture2D":
        df = getattr(cfg.data, "df", 3.0)
        scale = float(getattr(cfg.data, "scale", 1.0))
        means, probs = get_student_mixture_params(cfg)
        dataset = StudentMixture2D_Finite(n_samples=n_samples, seed=seed, df=df, scale=scale, probs=probs, means=means)
        return dataset.data.clone()

    raise ValueError(f"Unsupported toy dataset: {ds}")


@torch.no_grad()
def sample_model(
    cfg,
    model: torch.nn.Module,
    *,
    n_samples: int,
    batch_size: int,
    seed: int,
    data_init: bool,
) -> torch.Tensor:
    device = cfg.device

    fork_devices = None
    if device.type == "cuda":
        if device.index is not None:
            fork_devices = [device.index]
        else:
            fork_devices = list(range(torch.cuda.device_count()))

    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        sigmas_th = get_sigmas(cfg).to(device)
        sigmas = sigmas_th.cpu().numpy()

        init_all: torch.Tensor
        if data_init:
            # Start from true samples perturbed at the largest noise level.
            init_all = sample_true(cfg, n_samples=n_samples, seed=seed).to(device)
            init_all = init_all + sigmas_th[0] * torch.randn_like(init_all)
        else:
            if cfg.data.dataset == "Uniform1D":
                xmin, xmax = -3.0, 4.0
                init_all = torch.rand(n_samples, 1, device=device)
                init_all = init_all * (xmax - xmin) + xmin
            elif cfg.data.dataset == "Uniform2D":
                xmin = float(getattr(cfg.data, "xmin", 0.0)) - 1.0
                xmax = float(getattr(cfg.data, "xmax", 1.0)) + 1.0
                ymin = float(getattr(cfg.data, "ymin", 0.0)) - 1.0
                ymax = float(getattr(cfg.data, "ymax", 1.0)) + 1.0
                init_all = torch.rand(n_samples, 2, device=device)
                init_all[:, 0] = init_all[:, 0] * (xmax - xmin) + xmin
                init_all[:, 1] = init_all[:, 1] * (ymax - ymin) + ymin
            elif cfg.data.dataset == "StudentMixture2D":
                xmin, xmax = -10.0, 15.0
                init_all = torch.rand(n_samples, 2, device=device)
                init_all = init_all * (xmax - xmin) + xmin
            else:
                raise ValueError(f"Unsupported toy dataset: {cfg.data.dataset}")

        out_batches = []
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            init = init_all[start:end]
            samples = anneal_Langevin_dynamics(
                init,
                model,
                sigmas,
                n_steps_each=cfg.sampling.n_steps_each,
                step_lr=cfg.sampling.step_lr,
                final_only=True,
                verbose=False,
                denoise=cfg.sampling.denoise,
            )[-1]
            out_batches.append(samples.detach().cpu())

        return torch.cat(out_batches, dim=0)
