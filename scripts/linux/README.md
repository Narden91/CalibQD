# CalibQD Linux Server Launchers

Resumable bash launchers (`LF` line endings) for running the locked configuration (`configs/positive_eval_locked.json`) on fresh seeds `16..25` across all 5 tasks (`walker2d`, `hopper`, `halfcheetah`, `pen`, `ant`) with disjoint per-seed episode seeds (`seed * 1000 + 500`).

## Scripts

| Script | Purpose |
|---|---|
| `setup_env.sh` | Create Python 3.12+ `.venv`, install PyTorch (CPU or CUDA) + `.[mujoco,dev]`, verify core isolation & `pytest`, prefetch horizon-matched Minari datasets |
| `launch_benchmark.sh` | Run 5-task × 10-seed (`16..25`) confirmation with `--resume`, `full` perturbation suite, and extended baselines |
| `launch_ablations.sh` | Run leak-free calibration (`16..25`) + causal ablations (`16..20`): 4-way detector, 3-way adapter, explicit-elite vs distilled, Pillar-1 QD calibration, TD3+BC, `eta` |
| `launch_latency.sh` | Profile warmed GPU CUDA Graphs + CPU 1t/4t latency loading locked stage checkpoints |
| `sync_and_report.sh` | Run `manuscript/scripts/sync_results.py` and optionally build `manuscript/main.pdf` |
| `launch_status.sh` | Print tmux status, active Python PIDs, completed seeds per task, JSON artifacts, and log tails |
| `run_all.sh` | Master runner (`--tmux`, `--parallel`, `--sequential`, `--cpu`, `--cuda cu124`) |

## Quick Start

```bash
# 0. Bootstrap environment once (use --cpu on CPU-only servers or --cuda cu124 on GPU servers)
bash scripts/linux/setup_env.sh --cpu --prefetch-datasets

# 1. Run 1-seed smoke check (~2 min)
bash scripts/linux/launch_benchmark.sh --smoke

# 2. Launch full locked suite in detached tmux (20+ core CPU server)
bash scripts/linux/run_all.sh --tmux --skip-setup --parallel --threads 4

# 2b. Or on a single GPU / <= 8-core server (sequential tasks)
bash scripts/linux/run_all.sh --tmux --skip-setup --sequential --threads 4

# 3. Monitor progress
bash scripts/linux/launch_status.sh
```

## Pulling Results Back to Local Workstation

```bash
rsync -avh --progress \
  user@server:/path/to/CalibQD/outputs/benchmarks_heldout/ \
  outputs/benchmarks_heldout/

rsync -avh --progress \
  user@server:/path/to/CalibQD/outputs/ablations_heldout/ \
  outputs/ablations_heldout/
```
