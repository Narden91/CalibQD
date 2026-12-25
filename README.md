# CalibQD (`calibqd`)

Conformal value-predictive quality-diversity repertoires for fast-slow continuous control.

`calibqd` trains a value-predictive latent world model and a detached state-delta ensemble offline, fits leak-free Mondrian conformal uncertainty tables strictly on a validation split, evolves a return-weighted decoupled-prior CMA-MAE skill repertoire, and distills the repertoire into one latent actor. Online, it routes across fast System 1 execution, uncertainty-scaled backup switching with two-niche adapted nominal probing, and brief Tier-3-first residual-adapted MPPI (`RA-MPPI`).

## Installation

Core calibration and quality-diversity modules (`MondrianEnsembleCalibrator`, `UncertaintyCMAMAE`) depend only on `numpy`, `torch`, and `ribs`. They run without `mujoco` or `minari`.

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"            # Core package (no MuJoCo/Minari)
uv pip install -e ".[mujoco,dev]"     # Full MuJoCo / Minari benchmark suite
```

> **Windows NVIDIA GPU note:** PyPI `torch` wheels on Windows are CPU-only. Install CUDA PyTorch first:
> ```powershell
> uv pip install --index-url https://download.pytorch.org/whl/cu130 torch
> uv pip install -e ".[mujoco,dev]"
> ```

## Standalone Quickstart (No MuJoCo Required)

```python
import numpy as np
from calibqd import ConformalConfig, MondrianEnsembleCalibrator, QDConfig, UncertaintyCMAMAE

rng = np.random.default_rng(0)
preds = rng.uniform(0.0, 100.0, size=200)
raw_spread = rng.uniform(0.1, 0.4, size=200)
targets = preds + rng.normal(0.0, raw_spread * 3.0)

cal = MondrianEnsembleCalibrator(ConformalConfig(alpha=0.10, num_strata=4, min_stratum_episodes=40))
cal.fit_horizon(horizon=25, pred_returns=preds, target_returns=targets, raw_spreads=raw_spread)

qd = UncertaintyCMAMAE(solution_dim=16, u_max=cal.u_max(25), config=QDConfig(grid_dims=(10, 10)))
candidates = qd.ask()
```

## Verification and Benchmarks

```bash
pytest tests/ -q --tb=short -x
ruff check src scripts tests manuscript/scripts/sync_results.py
calibqd check-env
calibqd verify-config --config configs/positive_eval_locked.json
```

Run locked held-out multi-seed benchmarks, causal ablations, or GPU/CPU latency profiling:

```bash
python -u scripts/run_benchmark.py --config configs/positive_eval_locked.json --task walker2d --seeds 6 7 8 9 10 11 --uncertainty-source auto --perturbation-suite all --eval-episodes 10 --resume --output-dir outputs/benchmarks_v3_heldout
python -u scripts/run_m3_ablations.py --config configs/positive_eval_locked.json --output-dir outputs/m3_ablations
python -u scripts/profile_latency.py --config configs/positive_eval_locked.json --output outputs/m3_ablations/latency_profile.json
```

## Repository Layout

- [doc/overview.md](doc/overview.md) — Plain-language walkthrough and module map.
- [doc/design.md](doc/design.md) — Locked technical design, datasets, and held-out benchmark summary.
- `src/calibqd/` — Core package (`config`, `conformal`, `world_model`, `qd`, `policy`, `agent`, `checkpoints`, `datasets`, `environments`, `metrics`, `baselines`, `cli`).
- `configs/` — Pinned experiment configs (`positive_eval_locked.json`, `phase2_pilot.json`, `walker2d_validation.json`).
- `scripts/` — Benchmark, ablation, validation, and latency profiling runners.
- `manuscript/` — Springer *Machine Learning* LaTeX source (`main.tex`), BibTeX (`references.bib`), and table sync script (`scripts/sync_results.py`).
- `tests/` — MuJoCo-free unit tests (`test_core.py`) and end-to-end integration tests (`test_integration.py`).

## License

MIT — see [LICENSE](LICENSE).
