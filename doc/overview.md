# CalibQD Explained Simply

Imagine teaching a two-legged robot to walk using only saved video logs from past runs. You cannot run millions of fresh trials in the real world because real trials cost time and break hardware.

Now suppose someone straps a heavy backpack onto that robot at test time. Its usual fast running gait stumbles and falls. A careful planner that simulates every future step from scratch could save it, yet running a full planner on every millisecond is far too slow.

**CalibQD** solves both problems together. Offline, it builds a library of backup walking styles inside a fast simulator learned from past logs, while blocking fake "too-good-to-be-true" styles that fool the learned simulator. Online, it runs one fast habit by default, switches to a safer backup style in under a millisecond if things feel off, and calls a short-term physics planner only when every backup style fails.

---

## Why Naive Approaches Break

Three things go wrong when you try to build this the obvious way:

1. **Learned simulators hallucinate.** If you search for the highest-scoring robot behavior inside a learned simulator, the search quickly finds weird motions that exploit bugs in the simulator. They look great in imagination and face-plant in reality.
2. **Raw ensemble uncertainty lies about scale.** Training 8 copies of a simulator (an ensemble) tells you *which* rollout is riskier than another, yet the raw spread is far too narrow. Past work (`[C57]`) measured true errors falling inside the raw 1-sigma band only `4.6%` of the time instead of `68%`.
3. **One fixed policy breaks when physics change, while always-on planning is too slow.** A single fast policy fails when mass or friction changes. Running trajectory optimization (MPPI) on every step wastes compute during normal walking—and fails anyway if the learned simulator is wrong about the new mass.

---

## How CalibQD Works in Five Plain Steps

```mermaid
flowchart LR
    D["Saved Multi-Style Logs (Minari)"] --> WM["1. ValueEnsemble (world_model.py)"]
    WM --> CAL["2. MondrianEnsembleCalibrator (conformal.py)"]
    CAL --> QD["3. UncertaintyCMAMAE (qd.py)"]
    QD --> ACT["4. LatentActor (policy.py)"]
    ACT --> RUN["5. DualProcessAgent (agent.py)"]

    RUN -->|"Residual <= limit (< 1 ms)"| S1["Fast Habit (System 1)"]
    RUN -->|"Residual > limit, backup fits (< 1 ms)"| NS["Pick Safer Backup Style (UCB)"]
    RUN -->|"All backups out of trust zone (< 25 ms)"| S2["Adapt Dynamics + Plan (RA-MPPI)"]
```

### Step 1: Learn a Fast Simulator + Physics Watchdog (`world_model.py`)
`ValueEnsemble` learns from saved logs that mix slow, medium, and fast policies (for example, `3,022` `Walker2d` episodes of length `>= 25`).
- **Train-only normalization (`fit_normalizers`)**: Observation, state-delta, reward, return, and auxiliary statistics are fit strictly on the training split so every loss term trains at `O(1)` scale while predictions unscale back to exact physical return units.
- **Value-predictive world model**: An encoder shrinks each robot state $s_t$ into a compact latent vector $z_t$. Eight batched GPU heads (`EnsembleMLP`) predict future latent states, rewards, and returns conditioned on the behavior style $c$ (torso pitch and RMS torque effort). Because we already have full saved episodes, we label every trajectory chunk with the behavior style it actually produced (*hindsight relabeling*).
- **Detached physics watchdog**: Optimizing purely for return predictions can blur raw physics details, while forcing exact next-state prediction can hurt long-term value planning (`[C20]`). So we train a separate 8-head next-state predictor (`StateDeltaEnsemble`) with a separate optimizer and zero gradients flowing back into the latent encoder.

### Step 2: Fix the Uncertainty Scale With Held-Out Episodes (`conformal.py`)
`MondrianEnsembleCalibrator` takes a held-out set of saved episodes that the world model never trained on (`15%` of episodes, at least `40` episodes per return bucket).
- **One slice per episode**: Steps inside the same episode are correlated, so treating every step as independent breaks statistical coverage (`[C12]`). We draw one slice per held-out episode instead.
- **Two horizons (`w = 5` and `H = 25`)**: Short online windows (`w = 5`) combine state-anchored value spread and state-delta spread via `rms` quadrature with Beta-Binomial PAC scaling (`pac_delta = 0.10`) plus per-stratum dynamics limits. Long archive search (`H = 25`) keeps latent value-head spread with split conformal scaling (`alpha = 0.10`) to avoid open-loop state-space compounding.
- **Return buckets (Mondrian bins)**: High-return runs have different error tails than slow runs. Splitting episodes into 4 equal-count return buckets (or 3 buckets if fewer than 160 episodes exist) gives each bucket its own multiplier and dynamics limit, lifting `Walker2d` test coverage from `51.7%` raw 1-sigma to `98.0%` overall (`97.1%` worst bucket).

### Step 3: Search for Diverse, Trustworthy Backup Styles (`qd.py`)
`UncertaintyCMAMAE` runs Quality-Diversity search (`CMA-MAE` via `pyribs` with $O(d)$ `LM-MA-ES`) inside the learned simulator on the GPU.
- **Decoupled priors**: We train an expert raw-state behavior-cloning policy (`pi_nom`) on top-return episodes for fast nominal walking, and a separate broad latent prior (`pi_prior`) on all `simple+medium+expert` episodes to anchor `CMA-MAE` residuals across the 10×10 style grid.
- **Two guards against hallucination**:
  1. Every candidate's score subtracts both scaled return uncertainty and style-prediction spread:
     $$F_{\text{LCB}}(\theta) = \hat{J}(\theta) - \beta_v \hat{u}_{\text{cal}}^{(H)}(\theta) - \beta_b \|\sigma_b(\theta)\|_1.$$
  2. Any candidate whose uncertainty exceeds $u_{\max}$ (the 95th percentile of held-out calibration spread) is rejected before it enters the grid.

### Step 4: Compress the Grid Into One Fast Actor (`policy.py`)
Keeping 100 separate neural networks and routing between them at test time hurts accuracy (`[C49]`) and burns memory. `distill_archive` trains one small network (`LatentActor`, $\pi_\psi(a \mid z, c)$) on detached training latents across all archive styles, while nominal cell `0` runs $\pi_{\text{nom}}$ directly.

### Step 5: Three-Speed Control Online (`agent.py`)
`DualProcessAgent` checks non-overlapping `w = 5`-step windows (plus betting CUSUM and per-stratum dynamics limits):
- **Speed 1 — Fast Habit (`system1`)**: Real reward plus next-state value matches the prediction within calibrated limits. Keep running $\pi_{\text{nom}}$ or the active backup style (`~2–6 ms/step` amortized).
- **Speed 2 — Zero-Search Style Switch (`niche_switch`)**: Prediction or dynamics error breaks the limit, yet at least one backup style sits inside $\tau_{\text{OOS}}$. Score all grid styles in one parallel GPU pass over `2w` adapted steps using horizon-normalized adapted reward $R_{2w} / (1 - \gamma^{2w})$ (avoiding stale nominal $V_{\text{nom}}$), switch to the UCB winner, monitor the active backup under the adapted model, and return to $\pi_{\text{nom}}$ only when nominal dynamics recover.
- **Speed 3 — Adapted Planner (`system2_ra_mppi`)**: Every backup style leaves the trust zone or fails under adapted monitoring. Fit a diagonal-affine dynamics adapter ($g \odot \Delta \hat{s}_{\text{nom}} + b$) plus reward offset over the last `48` real transitions (`< 1 ms`), then run short-horizon uncertainty-penalized MPPI (`RA-MPPI`, `~8–12 ms/step`).

---

## Code Walkthrough

Every part of the system maps to a focused module in `src/calibqd/` or `scripts/`:

| File | Main Class / Function | What It Does | Needs MuJoCo? |
| :--- | :--- | :--- | :---: |
| `src/calibqd/config.py` | `CalibQDConfig` | Frozen dataclasses and JSON load/save for pinned runs | No |
| `src/calibqd/conformal.py` | `MondrianEnsembleCalibrator` | Fits paired `(w, H)` quantile-binned scale tables on episode slices | No |
| `src/calibqd/world_model.py` | `ValueEnsemble`, `StateDeltaEnsemble`, `train_world_model` | Batched latent world model, train-only normalizers, detached physics watchdog | No |
| `src/calibqd/qd.py` | `UncertaintyCMAMAE`, `evolve_repertoire` | Batched GPU rollouts, LCB scoring, `u_max` filter, `pyribs` `CMA-MAE` | No |
| `src/calibqd/policy.py` | `BaseBCPolicy`, `LatentActor`, `distill_archive` | Offline BC prior and detached-latent archive distillation | No |
| `src/calibqd/agent.py` | `DualProcessAgent`, `ResidualDynamicsAdapter`, `run_mppi_plan` | Stride-`w` 3-tier online control and rolling ridge `RA-MPPI` | No |
| `src/calibqd/datasets.py` | `FastHorizonSampler`, `split_episodes`, `load_minari_episodes` | Zero-leakage splits, GPU horizon sampling, lazy Minari loading | Lazy |
| `src/calibqd/environments.py` | `DynamicsPerturbation`, `PerturbedMuJoCoWrapper`, `evaluate_agent_in_env` | Mass/inertia/friction/actuator shifts and real MuJoCo rollout summaries | Lazy |
| `src/calibqd/metrics.py` | `fit_calibrators`, `evaluate_uncertainty_ranking`, `bootstrap_ci` | Offline calibrator fitting, Spearman ranking, CIs, paired significance tests | No |
| `src/calibqd/baselines.py` | `AlwaysOnMPCBaseline`, `DirectTakeoverBaseline`, `MultiPolicyRouterBaseline` | Matched control baselines sharing the `DualProcessAgent` interface | No |
| `src/calibqd/cli.py` | `calibqd check-env`, `calibqd verify-config` | Environment and JSON config checks | No |
| `scripts/run_validation.py` | `run_task_validation` | Single-seed validation check on multi-policy `Walker2d` | Yes |
| `scripts/run_benchmark.py` | `run_single_seed`, `aggregate_seed_runs` | Multi-seed benchmark runner across perturbations and baselines | Yes |

Minimal end-to-end call flow:

```python
from calibqd import (
    CalibQDConfig,
    DualProcessAgent,
    LatentActor,
    MondrianEnsembleCalibrator,
    ValueEnsemble,
)

cfg = CalibQDConfig.from_json("configs/walker2d_validation.json")
wm = ValueEnsemble(state_dim=17, action_dim=6, desc_dim=2, config=cfg.world_model)
cal = MondrianEnsembleCalibrator(cfg.conformal)
# After fitting train normalizers, training wm, fitting cal, and distilling actor:
actor = LatentActor(latent_dim=cfg.world_model.latent_dim, desc_dim=2, action_dim=6)
agent = DualProcessAgent(actor=actor, world_model=wm, calibrator=cal, archive_descriptors=grid_c, config=cfg.agent)
action, info = agent.act(obs)  # info.mode in {"system1", "niche_switch", "system2_ra_mppi"}
```

---

## Verified Validation Evidence (RTX 5080 — `overall_verdict = GO`)

We ran the clean end-to-end validation suite on `Walker2d-v5` (`3,022` episodes, `K = 8`, `seed = 42`, untouched datasets, splits, and thresholds). Full metrics live in `outputs/walker2d_validation/results.json`:

- **All 4 locked criteria passed (`overall_verdict = GO`)**:
  - **Criterion 1 — Calibration & error ranking (`>= 0.89` min stratum, `>= 0.72` probe $\rho$)**: `rms` quadrature reached **`0.7338`** combined probe Spearman $\rho$ (beating `max = 0.7109`, `state_delta = 0.7003`, `value = 0.6886`) and lifted held-out coverage from `51.7%` raw 1-sigma to **`98.0%`** overall (**`97.1%`** worst stratum, tightest mean bound `10.15`).
  - **Criterion 2 — Archive fill & hallucination cut (`>= 25%` fill, `>= 35%` gap cut)**: Penalized `CMA-MAE` filled **`63%`** (`63/100` elites) while cutting imagined-vs-real discounted elite return gap by **`64.7%`** (`404.0 -> 142.6`), with residual `LatentActor` distillation `val_mse = 0.0106`.
  - **Criterion 3 — Shifted backup niches (`>= 3` niches)**: **`4`** distinct archive cells beat nominal top-1 (`293.5`) by `>= 15%` under `1.5x` mass + `0.7x` actuator strength.
  - **Criterion 4 — `RA-MPPI` recovery & speed (`>= 15%` gain, `<= 25 ms/step`)**: Diagonal-affine `RA-MPPI` beat unadapted OOS MPPI by **`+25.97%`** (`316.6` vs `251.3`) on `mass_2.0x` at **`8.70 ms/step`**.
- **End-to-end dual-process control (`outputs/walker2d_validation/results.json`)**:
  - **Nominal parity**: `CalibQD` scored **`5,856.8`** (`99.85%` of `bc_base = 5,865.7`, `4.89 ms/step`, `0.85%` System 2).
  - **Shifted recovery (`mass_1.5x_act_0.7x`)**: `CalibQD` scored **`319.3 ± 12.7`** (`4.55 ms/step`, `0.0%` System 2), beating `bc_base` (`148.3 ± 170.6`, **`+115.3%`**) and `direct_takeover` (`243.9 ± 168.0`, **`+30.9%`** at `2.07x` lower latency).
- **8-baseline × 10-regime check (`outputs/walker2d_validation/benchmark_spot_check.json`)**:
  - Across 9 shifted regimes (`seed = 42`, `2` episodes each), `CalibQD` led all nominal-preserving baselines (`352.5` mean at `6.7 ms/step`, `4.5%` S2 vs `direct_takeover = 338.3` at `12.3 ms/step`, `35.9%` S2 and `multi_policy_router = 240.6`), with clear wins on `mass_2.0x` (`305` vs `27`), `knee_locked_0.0x` (`196` vs `123`), and `sudden_right_leg_weak_t150` (`957` vs `894`). Always-on MPC baselines lost `75%–87%` of nominal return (`737–1,374`) at `28.4–34.8 ms/step`.
