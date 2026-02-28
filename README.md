# Project Report: Generative_modeling_estimating_gradients_data_toy_experiments

This repository builds on the official NCSNv2 implementation from:

- Yang Song and Stefano Ermon,
  *Improved Techniques for Training Score-Based Generative Models*, 2020

The current codebase is focused on low-dimensional toy experiments:
- `Uniform1D`
- `Uniform2D`
- `StudentMixture2D`

## Setup

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
## Training

The training entry point is `main.py`.

General pattern:

```bash
.venv/bin/python main.py --config <config>.yml --doc <run_name> --exp experiments --seed 0 --ni
```

Examples:

```bash
.venv/bin/python main.py --config uniform_1d.yml --doc uniform1d_s0 --exp experiments --seed 0 --ni
.venv/bin/python main.py --config uniform_2d.yml --doc uniform2d_s0 --exp experiments --seed 0 --ni
.venv/bin/python main.py --config student_mixture_2d_dfinf_w95.yml --doc dfinf_w95_s0_v2 --exp experiments --seed 0 --ni
.venv/bin/python main.py --config student_mixture_2d_dfinf_w95_cond.yml --doc dfinf_w95_cond_s0 --exp experiments --seed 0 --ni
.venv/bin/python main.py --config student_mixture_2d_df5_w80.yml --doc df5_w80_s0_v2 --exp experiments --seed 0 --ni
.venv/bin/python main.py --config student_mixture_2d_df5_w80_cond.yml --doc df5_w80_cond_s0 --exp experiments --seed 0 --ni
```

Logs and checkpoints are written to:

```text
experiments/logs/<run_name>/
```

## Figures

The figure entry point is `evaluation/toy_figures.py`.

General pattern:

```bash
.venv/bin/python evaluation/toy_figures.py \
  --tag <figure_tag> \
  --config-true configs/<config>.yml \
  --n-samples 20000 \
  --out-dir experiments/figures \
  --run label=<label>,config=configs/<config>.yml,doc=<run_name>,ckpt_id=<ckpt>
```

Examples:

### Uniform 1D

```bash
.venv/bin/python evaluation/toy_figures.py \
  --tag uniform1d_compare \
  --config-true configs/uniform_1d.yml \
  --n-samples 20000 \
  --out-dir experiments/figures \
  --run label=uncond,config=configs/uniform_1d.yml,doc=uniform1d_s0,ckpt_id=8000
```

### Uniform 2D

```bash
.venv/bin/python evaluation/toy_figures.py \
  --tag uniform2d_compare \
  --config-true configs/uniform_2d.yml \
  --n-samples 20000 \
  --out-dir experiments/figures \
  --run label=uncond,config=configs/uniform_2d.yml,doc=uniform2d_s0,ckpt_id=8000
```

### Gaussian mixture: unconditioned vs sigma-conditioned

```bash
.venv/bin/python evaluation/toy_figures.py \
  --tag dfinf_w95_compare \
  --config-true configs/student_mixture_2d_dfinf_w95_cond.yml \
  --n-samples 20000 \
  --out-dir experiments/figures \
  --run label=uncond,config=configs/student_mixture_2d_dfinf_w95.yml,doc=dfinf_w95_s0_v2,ckpt_id=10000 \
  --run label=cond,config=configs/student_mixture_2d_dfinf_w95_cond.yml,doc=dfinf_w95_cond_s0,ckpt_id=10000
```

### Student-t mixture (`df = 5`): unconditioned vs sigma-conditioned

```bash
.venv/bin/python evaluation/toy_figures.py \
  --tag df5_w80_compare \
  --config-true configs/student_mixture_2d_df5_w80_cond.yml \
  --n-samples 20000 \
  --out-dir experiments/figures \
  --run label=uncond,config=configs/student_mixture_2d_df5_w80.yml,doc=df5_w80_s0_v2,ckpt_id=10000 \
  --run label=cond,config=configs/student_mixture_2d_df5_w80_cond.yml,doc=df5_w80_cond_s0,ckpt_id=10000
```

Generated figures are written to:

```text
experiments/figures/
```
