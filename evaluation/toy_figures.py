from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.toy_common import (
    get_student_mixture_params,
    load_config_safe,
    load_score_model,
    sample_model,
    sample_true,
)
from evaluation.toy_plotting import (
    figure_title_from_config,
    plot_student_mixture_scatter,
    plot_student_mixture_tails,
    plot_uniform1d_figure,
    plot_uniform2d_scatter,
)


@dataclass(frozen=True)
class RunSpec:
    label: str
    config_path: Path
    doc: str
    ckpt_id: int


def parse_run_spec(s: str) -> RunSpec:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    kv: Dict[str, str] = {}
    for p in parts:
        if "=" not in p:
            raise ValueError(f"Invalid --run part '{p}'. Expected key=value.")
        k, v = p.split("=", 1)
        kv[k.strip()] = v.strip()

    missing = [k for k in ("label", "config", "doc", "ckpt_id") if k not in kv]
    if missing:
        raise ValueError(f"--run missing keys: {missing}. Got: {kv}")

    return RunSpec(
        label=kv["label"],
        config_path=Path(kv["config"]),
        doc=kv["doc"],
        ckpt_id=int(kv["ckpt_id"]),
    )


def resolve_ckpt(doc: str, ckpt_id: int) -> Path:
    return Path("experiments") / "logs" / doc / f"checkpoint_{ckpt_id}.pth"


def main() -> None:
    p = argparse.ArgumentParser(description="Generate toy experiment figures.")
    p.add_argument("--tag", type=str, required=True, help="Tag used in output filenames.")
    p.add_argument("--config-true", type=str, required=True, help="Config used to sample true data.")
    p.add_argument("--run", type=str, action="append", default=[], help="Run spec: label=...,config=...,doc=...,ckpt_id=...")
    p.add_argument("--n-samples", type=int, default=10000, help="Samples per set for figures.")
    p.add_argument("--batch-size", type=int, default=4096, help="Batch size for Langevin sampling.")
    p.add_argument("--seed", type=int, default=0, help="Seed for model sampling init.")
    p.add_argument("--real-seed", type=int, default=42, help="Seed for true sample set.")
    p.add_argument("--out-dir", type=str, default="experiments/figures", help="Output directory for images.")
    p.add_argument("--no-tails", action="store_true", help="Skip tail plots (StudentMixture2D only).")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_true = load_config_safe(Path(args.config_true))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_true.device = device

    x_true = sample_true(cfg_true, n_samples=args.n_samples, seed=args.real_seed)
    sample_sets: List[Tuple[str, torch.Tensor]] = [("true", x_true)]

    run_specs = [parse_run_spec(s) for s in args.run]
    for rs in run_specs:
        cfg = load_config_safe(rs.config_path)
        cfg.device = device
        ckpt_path = resolve_ckpt(rs.doc, rs.ckpt_id)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
        model = load_score_model(cfg, ckpt_path, device)
        x = sample_model(
            cfg,
            model,
            n_samples=args.n_samples,
            batch_size=args.batch_size,
            seed=args.seed,
            data_init=bool(getattr(cfg.sampling, "data_init", True)),
        )
        sample_sets.append((rs.label, x))

    title = figure_title_from_config(cfg_true)
    ds = cfg_true.data.dataset

    if ds == "Uniform1D":
        fig1d_path = out_dir / f"{args.tag}_1d.png"
        plot_uniform1d_figure(sample_sets, fig1d_path, title=title)
        print(f"wrote {fig1d_path}")
        return

    if ds == "Uniform2D":
        scatter_path = out_dir / f"{args.tag}_scatter.png"
        plot_uniform2d_scatter(sample_sets, scatter_path, title=title)
        print(f"wrote {scatter_path}")
        return

    if ds != "StudentMixture2D":
        raise ValueError(f"Unsupported dataset for figure generation: {ds}")

    means, probs = get_student_mixture_params(cfg_true)

    scatter_path = out_dir / f"{args.tag}_scatter.png"
    plot_student_mixture_scatter(sample_sets, means, scatter_path, title=title)
    print(f"wrote {scatter_path}")

    if not args.no_tails:
        tails_path = out_dir / f"{args.tag}_tails.png"
        plot_student_mixture_tails(sample_sets, means, probs, tails_path, title=title)
        print(f"wrote {tails_path}")


if __name__ == "__main__":
    main()
