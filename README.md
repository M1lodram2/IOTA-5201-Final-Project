# CrossQ at a Fixed Interaction Budget

This repository reproduces CrossQ and compares how critic width, critic normalization, and batch size affect learning under a budget of 300,000 environment transitions per run. It uses Gymnasium MuJoCo and the SAC and CrossQ implementations in Stable-Baselines3 and SB3-Contrib.

## Experiment design

| Experiment | Environments | Conditions |
| --- | --- | --- |
| Reproduction and width study | Hopper-v4 and Walker2d-v4 | SAC and CrossQ with critic widths 256 and 1024 at UTD 1, plus SAC width 256 at UTD 4 |
| Normalization and batch study | Hopper-v4 | Joint BatchNorm, separate BatchNorm, and LayerNorm in a width-1024 CrossQ critic, each at batch sizes 256 and 32 |

Each condition uses training seeds 0, 1, and 2. The full matrix has 48 runs. The actor has two hidden layers of width 256 throughout. The main CrossQ comparison uses Batch Renormalization. The second study keeps actor normalization fixed and varies the critic normalizer. UTD is the number of critic updates per environment transition after exploration.

The configuration files and their checksums are in `configs/full/` and `configs/manifest.json`. Training and normalization code are in `code/train.py` and `code/variants.py`. Running `python code/make_matrix.py` verifies or regenerates the fixed configuration files.

## Setup

Use Python 3.11. The Linux command sequence below installs the verified stack for an RTX 5090 with CUDA 12.8.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-server-lock.txt --index-url https://pypi.org/simple
python -m pip check
python code/gpu_preflight.py
```

For Windows CPU testing and analysis, use an ASCII-only clone and environment path for MuJoCo.

```powershell
py -3.11 -m venv .venv
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
& $projectPython -m pip install -r requirements.txt
& $projectPython -m pip check
```

Substitute `& $projectPython` for `python` when using the Windows environment. Select a suitable [PyTorch wheel](https://pytorch.org/get-started/previous-versions/) for other devices.

## Train and evaluate

Run these commands from the repository root. The first command is an independent 300,000-step run. The second starts the 48-run matrix with up to three concurrent CUDA workers.

```bash
python code/train.py --config configs/full/Hopper-v4_crossq_w1024_s0.json --out results/single_crossq_seed0 --device cuda
python code/run_matrix.py --configs configs/full --results results/full --device cuda --workers 3
python code/inspect_progress.py --configs configs/full --results results/full
```

Use `--device cpu` for CPU runs. Each evaluation averages ten deterministic episodes at step 0, every 10,000 environment transitions, and after the final update. Each run writes `config.json`, `provenance.json`, `parameters.json`, `evaluations.jsonl`, `progress.csv`, `status.json`, and `model.zip` in its results directory.

To retry a matrix, copy validated complete runs to a fresh results directory and keep the original worker count.

```bash
python code/prepare_retry.py --configs configs/full --previous results/full --out results/retry
python code/run_matrix.py --configs configs/full --results results/retry --device cuda --workers 3
```

## Analyze and test

After all 48 runs finish, generate tables, learning curves, and Q-value diagnostics. Use a new output directory for each invocation.

```bash
python code/analyze.py --configs configs/full --results results/full --output analysis/full
python code/plot_reproduction.py --configs configs/full --results results/full --output analysis/reproduction
python code/plot_paired_effects.py --configs configs/full --results results/full --output analysis/paired
python code/export_report_tables.py --configs configs/full --results results/full --output analysis/tables
python -m pytest code -q
```

The primary measure is mean return at 300,000 transitions. Normalized AUC is the trapezoidal average of evaluation return over the interaction budget. Aggregates use the mean and sample standard deviation across the three training seeds. Paired effects compare matching seeds. Recorded elapsed times include the effects of run concurrency.

## References and implementation

- [CrossQ, Bhatt et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/f381114cf5aba4e45552869863deaaa7-Paper-Conference.pdf)
- [Soft Actor-Critic, Haarnoja et al., ICML 2018](https://proceedings.mlr.press/v80/haarnoja18b.html)
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) and [SB3-Contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib)
