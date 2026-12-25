# CalibQD (`calibqd`)

Conformal value-predictive quality-diversity repertoires for fast-slow sequential control.

`calibqd` evolves a diverse skill archive inside an offline world model under Mondrian conformal uncertainty, distills the archive into one fast latent System 1 actor (`< 1 ms`), and switches backup niches before escalating to online residual-adapted System 2 MPPI (`RA-MPPI`).

## Installation

Core calibration and quality-diversity modules (`MondrianEnsembleCalibrator`, `UncertaintyCMAMAE`) depend only on `numpy`, `torch`, and `ribs`. They run without `mujoco` or `minari`.

### Core package (Linux / macOS / Windows)

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

### Full MuJoCo / Minari benchmark suite

```bash
uv pip install -e ".[mujoco,dev]"
```

> **Windows NVIDIA GPU note**: PyPI `torch` wheels on Windows are CPU-only. Install CUDA PyTorch first:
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

## Verification and CLI

```bash
pytest tests/ -v --tb=short -x
ruff check src/ scripts/ tests/
calibqd check-env
calibqd verify-config --config configs/walker2d_validation.json
```

Run the single-seed validation suite on multi-policy `Walker2d`:

```bash
python -u scripts/run_validation.py --tasks walker2d --output-dir outputs/validation
```

Run multi-seed comparisons against matched baselines:

```bash
python -u scripts/run_benchmark.py --task walker2d --seeds 0 1 2 3 4 --output-dir outputs/benchmarks
```

## Repository Layout

- [doc/overview.md](doc/overview.md) — Plain-language walkthrough, diagrams, and code map.
- [doc/design.md](doc/design.md) — Technical design, validation criteria, baselines, and schedule.
- [doc/research_gaps.md](doc/research_gaps.md) — Literature gaps targeted by `CalibQD`.
- [doc/prior_work.md](doc/prior_work.md) & [doc/design_review.md](doc/design_review.md) — Prior-work separation and closed pre-build checks.
- `src/calibqd/` — Core package (`config.py`, `conformal.py`, `world_model.py`, `qd.py`, `policy.py`, `agent.py`, `checkpoints.py`, `datasets.py`, `environments.py`, `metrics.py`, `baselines.py`, `cli.py`).
- `scripts/run_validation.py` — Single-seed validation suite on multi-policy `Minari` MuJoCo tasks.
- `scripts/run_benchmark.py` — Multi-seed benchmark runner with 5-stage SHA-256 checkpoint caching, bootstrapped 95% CIs, and paired permutation p-values.
- `scripts/run_ablations.py` — Controlled multi-seed ablation runner (`1.1–1.4` and post-hoc switch-gate diagnostic) reusing saved stage checkpoints.
- `configs/walker2d_validation.json` & `configs/phase2_pilot.json` — Pinned settings, dataset splits, and validation thresholds.
- `tests/` — MuJoCo-free unit tests (`test_core.py`) and end-to-end MuJoCo integration tests (`test_integration.py`).

## License

MIT — see [LICENSE](LICENSE).
