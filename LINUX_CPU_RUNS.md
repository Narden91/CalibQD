# Linux CPU Long-Run Guide (`LINUX_CPU_RUNS.md`)

Commands to run the remaining long `CalibQD` experiments on a headless Linux server without a GPU.

All runner scripts (`run_benchmark.py`, `run_m3_ablations.py`, `profile_latency.py`) fall back to CPU automatically when CUDA is absent (`"device": "auto"` in `configs/positive_eval_locked.json`).

---

## 1. Environment Setup (No GPU)

Install `uv`, create a Python `3.12` virtual environment, and install CPU-only PyTorch first so `pip` does not download CUDA wheels:

```bash
git clone <your-repo-url> CalibQD
cd CalibQD

uv venv --python 3.12 .venv
source .venv/bin/activate

uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -e ".[mujoco,dev]"
```

Check the install before starting long jobs:

```bash
calibqd check-env
calibqd verify-config --config configs/positive_eval_locked.json
pytest tests/test_core.py -q --tb=short -x
```

### CPU Thread Pinning

`CalibQD` trains compact MLPs (`width=256`, `K=8`) and steps MuJoCo sequentially. Using too many OpenMP threads per process slows runs down. Pin `2` to `4` threads per worker and run the four environments in parallel instead:

```bash
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
mkdir -p logs outputs/dataset_cache
```

Run long commands inside `tmux` or `screen` so SSH disconnects do not stop them.

---

## 2. Optional: Copy Existing Workstation Outputs

`outputs/` is gitignored. On the RTX 5080 workstation, held-out seeds `6..11` (`outputs/benchmarks_v3_heldout/`) and 3-seed causal ablations (`outputs/m3_ablations/`) are already complete.

To avoid recomputing seeds `6..11`, copy them from your workstation to the Linux server before running Step 3:

> **Latency note:** Mixing GPU-timed `seeds 6..11` with CPU-timed `seeds 12..15` inside one `results.json` keeps return, coverage, elite, and Tier 3 metrics valid, but mixes GPU and CPU step latencies. For uniform latency across all 10 seeds, run `seeds 6..15` in a fresh output directory on one machine (or report GPU latency from `6..11` alongside the Linux CPU profile in Run 4).

```bash
# Run on your workstation (replace user@server:/path/to/CalibQD):
rsync -avh --progress outputs/benchmarks_v3_heldout/ user@server:/path/to/CalibQD/outputs/benchmarks_v3_heldout/
rsync -avh --progress outputs/m3_ablations/ user@server:/path/to/CalibQD/outputs/m3_ablations/
rsync -avh --progress outputs/benchmarks_v2/.dataset_cache/ user@server:/path/to/CalibQD/outputs/dataset_cache/
```

If you start from a clean server without copying `outputs/dataset_cache/`, download and cache all four Minari datasets sequentially once before launching parallel workers so two processes do not write the same `.npz` cache file at once:

```bash
python -u -c "
from pathlib import Path
from calibqd.datasets import load_minari_episodes
tasks = {
    'walker2d': ['mujoco/walker2d/simple-v0', 'mujoco/walker2d/medium-v0', 'mujoco/walker2d/expert-v0'],
    'hopper': ['mujoco/hopper/simple-v0', 'mujoco/hopper/medium-v0', 'mujoco/hopper/expert-v0'],
    'halfcheetah': ['mujoco/halfcheetah/simple-v0', 'mujoco/halfcheetah/medium-v0', 'mujoco/halfcheetah/expert-v0'],
    'pen': ['D4RL/pen/cloned-v2'],
}
for task, ds in tasks.items():
    eps, env_id, _ = load_minari_episodes(ds, task=task, gamma=0.99, min_episode_length=25, cache_dir=Path('outputs/dataset_cache'))
    print(f'Cached {task}: {len(eps)} episodes ({env_id})', flush=True)
"
```

---

## 3. Remaining Long Runs

### Run 1 — Expand Held-Out Confirmation to `S=10` (`seeds 6..15`, `10` eps/condition)

Expanding from `S=6` (`6..11`) to `S=10` (`6..15`) drops the exact sign-flip floor from $p_{\min} = 2/64 = 0.03125$ to $p_{\min} = 2/1024 = 0.00195$, allowing per-task and per-cell comparisons to clear BH-FDR ($q < 0.05$).

`--resume` skips any seed whose `seed_<k>.json` already matches `configs/positive_eval_locked.json` (`SHA-256: ea68823dff...`).

**Parallel across all 4 environments (recommended on servers with >= 16 CPU cores; each task writes its own directory):**

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4

python -u scripts/run_benchmark.py \
  --config configs/positive_eval_locked.json \
  --task walker2d \
  --seeds 6 7 8 9 10 11 12 13 14 15 \
  --uncertainty-source auto \
  --perturbation-suite all \
  --eval-episodes 10 \
  --max-eval-steps 1000 \
  --resume \
  --output-dir outputs/benchmarks_v3_heldout \
  --dataset-cache-dir outputs/dataset_cache \
  > logs/heldout_walker2d.log 2>&1 &

python -u scripts/run_benchmark.py \
  --config configs/positive_eval_locked.json \
  --task hopper \
  --seeds 6 7 8 9 10 11 12 13 14 15 \
  --uncertainty-source auto \
  --perturbation-suite all \
  --eval-episodes 10 \
  --max-eval-steps 1000 \
  --resume \
  --output-dir outputs/benchmarks_v3_heldout \
  --dataset-cache-dir outputs/dataset_cache \
  > logs/heldout_hopper.log 2>&1 &

python -u scripts/run_benchmark.py \
  --config configs/positive_eval_locked.json \
  --task pen \
  --seeds 6 7 8 9 10 11 12 13 14 15 \
  --uncertainty-source auto \
  --perturbation-suite all \
  --eval-episodes 10 \
  --max-eval-steps 200 \
  --resume \
  --output-dir outputs/benchmarks_v3_heldout \
  --dataset-cache-dir outputs/dataset_cache \
  > logs/heldout_pen.log 2>&1 &

python -u scripts/run_benchmark.py \
  --config configs/positive_eval_locked.json \
  --task halfcheetah \
  --seeds 6 7 8 9 10 11 12 13 14 15 \
  --uncertainty-source auto \
  --perturbation-suite all \
  --eval-episodes 10 \
  --max-eval-steps 1000 \
  --resume \
  --output-dir outputs/benchmarks_v3_heldout \
  --dataset-cache-dir outputs/dataset_cache \
  > logs/heldout_halfcheetah.log 2>&1 &

wait
echo "Run 1 finished."
```

**Sequential fallback (for smaller 4–8 core machines):**

```bash
for item in "walker2d:1000" "hopper:1000" "pen:200" "halfcheetah:1000"; do
  task="${item%%:*}"
  steps="${item##*:}"
  python -u scripts/run_benchmark.py \
    --config configs/positive_eval_locked.json \
    --task "$task" \
    --seeds 6 7 8 9 10 11 12 13 14 15 \
    --uncertainty-source auto \
    --perturbation-suite all \
    --eval-episodes 10 \
    --max-eval-steps "$steps" \
    --resume \
    --output-dir outputs/benchmarks_v3_heldout \
    --dataset-cache-dir outputs/dataset_cache \
    2>&1 | tee "logs/heldout_${task}.log"
done
```

---

### Run 2 — Leak-Free Held-Out Conformal Calibration (`S=10`, `seeds 6..15`)

Reuses the saved world-model checkpoints from Run 1 with zero retraining:

```bash
python -u scripts/run_m3_ablations.py \
  --config configs/positive_eval_locked.json \
  --tasks walker2d hopper halfcheetah pen \
  --seeds 6 7 8 9 10 11 12 13 14 15 \
  --checkpoint-root outputs/benchmarks_v3_heldout \
  --dataset-cache-dir outputs/dataset_cache \
  --output-dir outputs/m3_ablations_heldout \
  --skip-causal \
  2>&1 | tee logs/m3_calibration_heldout.log
```

---

### Run 3 — Expand Single-Factor Causal Ablations From `S=3` to `S=6` (`10` eps/condition)

Upgrades the descriptive 3-seed causal suite (3-way detector, single-factor `MPR-matched` distillation, `OnlineSGDDynamicsAdapter`, `TD3+BC` System 1 plug-in, and matched-reference Lemma 1 $\eta$ sweep) to 6 held-out seeds (`6..11`) reusing Run 1 world-model checkpoints:

```bash
python -u scripts/run_m3_ablations.py \
  --config configs/positive_eval_locked.json \
  --tasks walker2d hopper halfcheetah pen \
  --seeds 6 7 8 9 10 11 \
  --eval-episodes 10 \
  --checkpoint-root outputs/benchmarks_v3_heldout \
  --dataset-cache-dir outputs/dataset_cache \
  --output-dir outputs/m3_ablations \
  --skip-calibration \
  2>&1 | tee logs/m3_causal_6seed.log
```

*(To run all 10 held-out seeds `6..15`, replace `--seeds 6 7 8 9 10 11` with `--seeds 6 7 8 9 10 11 12 13 14 15`.)*

---

### Run 4 — Linux Server CPU Latency Profile

Profiles warmed end-to-end (`act` + `observe`) step latency on Linux CPU (`1` and `4` threads; add `8` if desired), reusing `seed 6` from Run 1:

```bash
python -u scripts/profile_latency.py \
  --config configs/positive_eval_locked.json \
  --task walker2d \
  --checkpoint-root outputs/benchmarks_v3_heldout \
  --dataset-cache-dir outputs/dataset_cache \
  --seed 6 \
  --warmup-steps 150 \
  --steps 300 \
  --cpu-threads 1 4 \
  --skip-gpu \
  --output outputs/m3_ablations/latency_profile_linux_cpu.json \
  2>&1 | tee logs/latency_linux_cpu.log
```

---

### Run 5 (Optional) — Benchmark With Extended Baselines (`MPR-matched` + `OnlineSGD`)

`run_benchmark.py --resume` checks that `include_extended_baselines` matches cached seeds, so write this to a separate directory (`outputs/benchmarks_v3_extended`) while reusing Run 1 stage checkpoints via `--checkpoint-dir`:

```bash
for item in "walker2d:1000" "hopper:1000" "pen:200" "halfcheetah:1000"; do
  task="${item%%:*}"
  steps="${item##*:}"
  python -u scripts/run_benchmark.py \
    --config configs/positive_eval_locked.json \
    --task "$task" \
    --seeds 6 7 8 9 10 11 \
    --uncertainty-source auto \
    --perturbation-suite all \
    --eval-episodes 10 \
    --max-eval-steps "$steps" \
    --include-extended-baselines \
    --resume \
    --checkpoint-dir "outputs/benchmarks_v3_heldout/${task}/checkpoints" \
    --output-dir outputs/benchmarks_v3_extended \
    --dataset-cache-dir outputs/dataset_cache \
    2>&1 | tee "logs/extended_${task}.log"
done
```

---

## 4. Monitor Progress and Sync Manuscript Tables

Check completed seed files while Run 1 is active:

```bash
find outputs/benchmarks_v3_heldout -name "seed_*.json" | sort
tail -n 20 logs/heldout_*.log
```

Once Runs 1–3 finish, copy `outputs/` back to your workstation (or run directly on the server) and regenerate all LaTeX tables and plot data:

```bash
python manuscript/scripts/sync_results.py \
  --multiseed-dir outputs/benchmarks_v3_heldout \
  --m3-dir outputs/m3_ablations \
  --strict
```

If TeX Live is installed, rebuild `manuscript/main.pdf`:

```bash
(cd manuscript && pdflatex -interaction=nonstopmode -halt-on-error main.tex && bibtex main && pdflatex -interaction=nonstopmode -halt-on-error main.tex && pdflatex -interaction=nonstopmode -halt-on-error main.tex)
```
