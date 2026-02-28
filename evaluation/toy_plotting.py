from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

matplotlib.use("Agg")


def pretty_run_label(label: str) -> str:
    mapping = {
        "true": "True data",
        "oracle": "Oracle score",
        "uncond": "Unconditioned model",
        "cond": "Sigma-conditioned model",
    }
    key = label.strip().lower()
    if key in mapping:
        return mapping[key]
    return label.replace("_", " ")


def run_color(label: str) -> str:
    key = label.strip().lower()
    if key == "true":
        return "green"
    if key == "uncond":
        return "blue"
    if key == "cond":
        return "tab:orange"
    if key == "oracle":
        return "tab:purple"
    return "tab:blue"


def _fmt_float(x: float) -> str:
    if float(x).is_integer():
        return str(int(x))
    return f"{x:.3g}"


def _fmt_df(df: object) -> str:
    try:
        v = float(df)
        if np.isinf(v):
            return "inf"
        return _fmt_float(v)
    except (TypeError, ValueError):
        return str(df)


def figure_title_from_config(cfg_true) -> str:
    if cfg_true.data.dataset == "Uniform1D":
        support = getattr(cfg_true.data, "support", "[0,1]")
        return f"Uniform1D, support={support}"
    if cfg_true.data.dataset == "Uniform2D":
        xmin = float(getattr(cfg_true.data, "xmin", 0.0))
        xmax = float(getattr(cfg_true.data, "xmax", 1.0))
        ymin = float(getattr(cfg_true.data, "ymin", 0.0))
        ymax = float(getattr(cfg_true.data, "ymax", 1.0))
        return f"Uniform2D, support=[{_fmt_float(xmin)},{_fmt_float(xmax)}] x [{_fmt_float(ymin)},{_fmt_float(ymax)}]"

    df = getattr(cfg_true.data, "df", None)
    rare_weight = getattr(cfg_true.data, "rare_weight", None)
    sep = getattr(cfg_true.data, "sep", None)
    parts = ["StudentMixture2D"]
    if df is not None:
        parts.append(f"df={_fmt_df(df)}")
    if rare_weight is not None:
        parts.append(f"rare={100.0 * float(rare_weight):.1f}%")
    if sep is not None:
        parts.append(f"sep={_fmt_float(float(sep))}")
    return ", ".join(parts)


def _component_title(k: int, means: torch.Tensor, probs: torch.Tensor) -> str:
    mu = means[k].detach().cpu().tolist()
    w = float(probs[k].item()) if probs is not None else None
    if w is None:
        return f"Component {k} (mu=[{mu[0]:.1f}, {mu[1]:.1f}])"
    return f"Component {k} (w={w:.2f}, mu=[{mu[0]:.1f}, {mu[1]:.1f}])"


def _survival_curve(vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    vals = np.asarray(vals, dtype=np.float64)
    vals = np.sort(vals)
    n = vals.size
    if n == 0:
        return vals, vals
    surv = (n - np.arange(n, dtype=np.float64)) / n
    return vals, surv


def _ecdf(vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    vals = np.asarray(vals, dtype=np.float64).reshape(-1)
    vals = np.sort(vals)
    n = vals.size
    if n == 0:
        return vals, vals
    ys = (np.arange(n, dtype=np.float64) + 1.0) / n
    return vals, ys


def _as_2d_float_tensor(x: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    if x.dim() == 1:
        x = x[:, None]
    if x.dim() != 2:
        raise ValueError(f"expected a 2D tensor, got shape {tuple(x.shape)}")
    return x.float()


@torch.no_grad()
def _nearest_mean_assignment(samples: torch.Tensor, means: torch.Tensor) -> torch.Tensor:
    samples = _as_2d_float_tensor(samples)
    means = _as_2d_float_tensor(means)
    if samples.shape[1] != means.shape[1]:
        raise ValueError(f"dim mismatch: samples dim={samples.shape[1]}, means dim={means.shape[1]}")

    diffs = samples[:, None, :] - means[None, :, :]
    dist2 = (diffs * diffs).sum(dim=-1)
    return dist2.argmin(dim=1)


def plot_uniform1d_figure(
    sample_sets: List[Tuple[str, torch.Tensor]],
    out_path: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    all_x = torch.cat([x for _, x in sample_sets], dim=0).detach().cpu().numpy().reshape(-1)
    xmin, xmax = np.percentile(all_x, 0.5), np.percentile(all_x, 99.5)
    pad = 0.05 * (xmax - xmin + 1e-6)
    bins = np.linspace(xmin - pad, xmax + pad, 120)

    for label, x in sample_sets:
        display_label = pretty_run_label(label)
        color = run_color(label)
        x_np = x.detach().cpu().numpy().reshape(-1)
        axes[0].hist(
            x_np,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.8,
            color=color,
            label=display_label,
        )
        xs, ys = _ecdf(x_np)
        axes[1].plot(xs, ys, linewidth=1.8, color=color, label=display_label)

    axes[0].set_title("Density")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("Density")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Empirical CDF")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("F(x)")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, alpha=0.3)

    if len(sample_sets) > 1:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 4), frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
    else:
        fig.tight_layout()
    fig.suptitle(title, y=0.98)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_student_mixture_scatter(
    sample_sets: List[Tuple[str, torch.Tensor]],
    means: torch.Tensor,
    out_path: Path,
    title: str,
) -> None:
    ncols = len(sample_sets)
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 6))
    if ncols == 1:
        axes = [axes]

    all_x = torch.cat([x for _, x in sample_sets], dim=0).detach().cpu().numpy()
    xmin, ymin = np.percentile(all_x[:, 0], 0.5), np.percentile(all_x[:, 1], 0.5)
    xmax, ymax = np.percentile(all_x[:, 0], 99.5), np.percentile(all_x[:, 1], 99.5)
    pad_x = 0.05 * (xmax - xmin + 1e-6)
    pad_y = 0.05 * (ymax - ymin + 1e-6)
    means_np = means.detach().cpu().numpy()

    for ax, (label, x) in zip(axes, sample_sets):
        x_np = x.detach().cpu().numpy()
        ax.scatter(x_np[:, 0], x_np[:, 1], alpha=0.5, s=1, c=run_color(label))
        ax.scatter(means_np[:, 0], means_np[:, 1], c="red", s=100, marker="x", linewidths=3, label="Means")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_title(pretty_run_label(label))
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal")
        ax.set_xlim(xmin - pad_x, xmax + pad_x)
        ax.set_ylim(ymin - pad_y, ymax + pad_y)
        ax.legend(loc="best")

    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_uniform2d_scatter(
    sample_sets: List[Tuple[str, torch.Tensor]],
    out_path: Path,
    title: str,
) -> None:
    ncols = len(sample_sets)
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 6))
    if ncols == 1:
        axes = [axes]

    all_x = torch.cat([x for _, x in sample_sets], dim=0).detach().cpu().numpy()
    xmin, ymin = np.percentile(all_x[:, 0], 0.5), np.percentile(all_x[:, 1], 0.5)
    xmax, ymax = np.percentile(all_x[:, 0], 99.5), np.percentile(all_x[:, 1], 99.5)
    pad_x = 0.05 * (xmax - xmin + 1e-6)
    pad_y = 0.05 * (ymax - ymin + 1e-6)

    for ax, (label, x) in zip(axes, sample_sets):
        x_np = x.detach().cpu().numpy()
        ax.scatter(x_np[:, 0], x_np[:, 1], alpha=0.5, s=1, c=run_color(label))
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_title(pretty_run_label(label))
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal")
        ax.set_xlim(xmin - pad_x, xmax + pad_x)
        ax.set_ylim(ymin - pad_y, ymax + pad_y)

    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_student_mixture_tails(
    sample_sets: List[Tuple[str, torch.Tensor]],
    means: torch.Tensor,
    probs: torch.Tensor,
    out_path: Path,
    title: str,
) -> None:
    means_cpu = means.detach().cpu()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=False, sharey=False)

    for label, x in sample_sets:
        display_label = pretty_run_label(label)
        color = run_color(label)
        x_cpu = x.detach().cpu()
        assign = _nearest_mean_assignment(x_cpu, means_cpu)
        for k in (0, 1):
            mask = assign == k
            if not torch.any(mask):
                continue
            abs_dev = (x_cpu[mask] - means_cpu[k]).abs().numpy()
            for j in (0, 1):
                xs, ys = _survival_curve(abs_dev[:, j])
                axes[k, j].plot(xs, ys, label=display_label, color=color, linewidth=1.8)

    probs_cpu = probs.detach().cpu() if probs is not None else None
    for k in (0, 1):
        for j in (0, 1):
            ax = axes[k, j]
            ax.set_yscale("log")
            ax.set_xlabel(f"|x_{j} - mu_{k},{j}|")
            ax.set_ylabel("P(T > t)")
            ax.set_title(f"{_component_title(k, means_cpu, probs_cpu)}, dim {j}")
            ax.grid(True, alpha=0.3)

    if len(sample_sets) > 1:
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 4), frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
    else:
        fig.tight_layout()
    fig.suptitle(title, y=0.98)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
