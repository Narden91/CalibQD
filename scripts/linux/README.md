# CalibQD Linux Server Launchers

Resumable bash launchers (`LF` line endings) for CPU-only (`Europa`) and GPU servers. All launchers support automatic core-aware multithreading (`--threads auto --seed-workers auto`), `--resume`, and disjoint per-seed episode seeds (`seed * 1000 + 500`).

## Scripts

| Script | Purpose |
|---|---|
| `setup_env.sh` | Create Python 3.12+ `.venv`, install PyTorch (CPU or CUDA) + `.[mujoco,dev]`, verify core isolation & `pytest`, prefetch Minari datasets |
| `launch_stage1.sh` | NeurIPS 2027 Stage-1 dev validation (`configs/neurips2027_stage1.json`, `seeds 0..2`, `walker2d`/`halfcheetah`/`ant` or `--all-5-tasks`, Suite A + Suite B, optional `--with-ablations`, `--with-latency`, `--tmux`) |
| `launch_stage2.sh` | NeurIPS 2027 Stage-2 locked confirmation (`configs/neurips2027_stage2_locked.json`, all 5 tasks, `seeds 26..35`, `10` eps, Suite A + Suite B, calibration + causal ablations on `26..30`, latency profile, `--tmux`) |
| `launch_benchmark.sh` | Multi-seed benchmark runner (`--resume`, `--threads auto`, `--seed-workers auto`, `--smoke`) |
| `launch_ablations.sh` | Leak-free calibration + causal ablations (4-way detector, OOS-MSE + 3-way adapter, explicit-elite vs distilled, Pillar-1 QD calibration on Suite A + Suite B, TD3+BC, `eta`) |
| `launch_latency.sh` | Warmed GPU CUDA Graphs + CPU 1t/4t latency profiler (nominal, shifted, and Suite A constrained) loading cached stage checkpoints |
| `launch_status.sh` | Live monitor for tmux, active PIDs, completed seeds, ablation/latency artifacts, and log tails (`--stage1` / `--stage2`) |
| `run_all.sh` | Master runner supporting `--stage1`, `--stage2`, `--tmux`, `--parallel`/`--sequential`, and `--threads auto` |
| `sync_and_report.sh` | Run `manuscript/scripts/sync_results.py` and optionally build `manuscript/main.pdf` |

## Multithreading Policy (`auto_size_multithread`)

When `--threads auto` and `--seed-workers auto` are used (the default in `launch_stage1.sh` and `launch_stage2.sh`), `common.sh` reads `nproc`, picks parallel task × seed workers, and allocates `floor(nproc / total_workers)` intra-op threads per worker (capped at `8` to match `K=8` ensemble `torch.bmm` heads) with `MKL_DYNAMIC=FALSE` and `TORCH_NUM_INTEROP_THREADS=1`.

## Quick Start (Europa CPU Server)

```bash
# 0. Bootstrap environment once and prefetch all 5 Minari tasks
bash scripts/linux/setup_env.sh --cpu --prefetch-datasets

# 1. Fast 1-seed Stage-1 smoke check
bash scripts/linux/launch_stage1.sh --smoke

# 2. Launch Stage-1 dev validation + ablations + latency in detached tmux (auto-multithreaded)
bash scripts/linux/launch_stage1.sh --tmux --with-ablations --with-latency

# 2b. Optional: check IQL vs BC across all 5 tasks in Stage 1
bash scripts/linux/launch_stage1.sh --tmux --all-5-tasks --with-ablations --with-latency

# 3. Monitor Stage 1
bash scripts/linux/launch_status.sh --stage1

# 4. After Stage-1 checks 1-4 pass and configs/neurips2027_stage2_locked.json is locked:
bash scripts/linux/launch_stage2.sh --tmux
bash scripts/linux/launch_status.sh --stage2
```

## Pulling Results Back to Local Workstation

```bash
# Stage 1
rsync -avh --progress user@europa:/path/to/CalibQD/outputs/neurips2027_stage1/ outputs/neurips2027_stage1/
rsync -avh --progress user@europa:/path/to/CalibQD/outputs/neurips2027_stage1_ablations/ outputs/neurips2027_stage1_ablations/

# Stage 2
rsync -avh --progress user@europa:/path/to/CalibQD/outputs/neurips2027_stage2/ outputs/neurips2027_stage2/
rsync -avh --progress user@europa:/path/to/CalibQD/outputs/neurips2027_stage2_ablations/ outputs/neurips2027_stage2_ablations/
```
