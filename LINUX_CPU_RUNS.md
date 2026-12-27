# Linux Server Run Guide (`LINUX_CPU_RUNS.md`)

Automated, resumable bash launchers for running the locked `CalibQD` confirmation suite (`configs/positive_eval_locked.json`, SHA-256 prefix `e4b739ea15`) on a headless Linux CPU or GPU server.

All runner scripts (`run_benchmark.py`, `run_causal_ablations.py`, `profile_latency.py`) fall back to CPU automatically when CUDA is absent (`"device": "auto"`).

---

## 1. Quick Start (`scripts/linux/`)

```bash
chmod +x scripts/linux/*.sh

# 1. Create .venv, install PyTorch (--cpu or --cuda cu124), verify tests, prefetch Minari datasets
bash scripts/linux/setup_env.sh --cpu --prefetch-datasets

# 2. Run 1-seed smoke check (~2 min)
bash scripts/linux/launch_benchmark.sh --smoke

# 3. Launch full 5-task x 10-seed (16..25) confirmation + ablations + latency in detached tmux
#    20+ core CPU server (parallel tasks, 4 threads each):
bash scripts/linux/run_all.sh --tmux --skip-setup --parallel --threads 4 --cpu

#    Single GPU or <= 8-core server (sequential tasks):
bash scripts/linux/run_all.sh --tmux --skip-setup --sequential --threads 4 --cuda cu124

# 4. Monitor live progress
bash scripts/linux/launch_status.sh
```

---

## 2. Stage-by-Stage Manual Launch

All launchers share `scripts/linux/common.sh` defaults:
- `CALIBQD_CONFIG=configs/positive_eval_locked.json`
- `CALIBQD_TASKS="walker2d hopper halfcheetah pen ant"`
- `CALIBQD_SEEDS="16 17 18 19 20 21 22 23 24 25"`
- `CALIBQD_SUITE=full` (`STANDARD_PERTURBATIONS + MODERATE_PERTURBATIONS + task faults`)
- `CALIBQD_EVAL_EPISODES=10` (disjoint episode seeds `seed * 1000 + 500 + ep_idx`)
- `CALIBQD_OUT_BENCH=outputs/benchmarks_heldout`
- `CALIBQD_OUT_ABL=outputs/ablations_heldout`
- `CALIBQD_CACHE_DIR=outputs/dataset_cache`
- `CALIBQD_LOG_DIR=logs/run`

Override any variable inline before running a stage:

```bash
# Run multi-seed benchmarks only (resumable via --resume)
bash scripts/linux/launch_benchmark.sh --parallel --threads 4

# Run leak-free calibration (16..25) + causal ablations (16..20), reusing locked checkpoints
bash scripts/linux/launch_ablations.sh --parallel --threads 4

# Run warmed GPU + CPU 1t/4t latency profiling from locked checkpoints (add --skip-gpu on CPU servers)
bash scripts/linux/launch_latency.sh --task walker2d --seed 16 --skip-gpu

# Sync verified JSONs into manuscript/generated/ (and optionally compile manuscript/main.pdf)
bash scripts/linux/sync_and_report.sh --strict
```

---

## 3. CPU Thread Pinning Notes

`CalibQD` trains compact MLPs (`width=256`, `K=8`) and steps MuJoCo sequentially. Too many OpenMP threads per worker slows execution. Pin `2` to `4` threads per worker (`--threads 4`) and run the five tasks in parallel (`--parallel`) on servers with 20+ CPU cores.

---

## 4. Pull Completed Results to Local Workstation

```bash
rsync -avh --progress \
  user@server:/path/to/CalibQD/outputs/benchmarks_heldout/ \
  outputs/benchmarks_heldout/

rsync -avh --progress \
  user@server:/path/to/CalibQD/outputs/ablations_heldout/ \
  outputs/ablations_heldout/
```

Then run local strict sync and verification:

```powershell
.\.venv\Scripts\python.exe manuscript/scripts/sync_results.py --strict
```
