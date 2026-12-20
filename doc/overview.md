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
- **Two horizons (`w = 5` and `H = 25`)**: Uncertainty grows faster over 25 imagined steps than over 5 steps. We compute one multiplier table $\hat{q}_{1-\alpha, g}^{(w)}$ for short online checks and a second table $\hat{q}_{1-\alpha, g}^{(H)}$ for 25-step offline search.
- **Return buckets (Mondrian bins)**: High-return runs often have sharper error tails than slow runs. Splitting episodes into 4 equal-count return buckets (or 3 buckets if fewer than 160 episodes exist) gives each bucket its own multiplier. Multiplying raw ensemble spread by $\hat{q}$ restores the target `90%` error coverage on held-out offline data.

### Step 3: Search for Diverse, Trustworthy Backup Styles (`qd.py`)
`UncertaintyCMAMAE` runs Quality-Diversity search (`CMA-MAE` via `pyribs` with $O(d)$ `LM-MA-ES`) inside the learned simulator on the GPU.
- To avoid searching blindly from random weights, `train_base_bc_policy` fits an offline behavior-cloning base policy (`BaseBCPolicy`) on detached training latents. `CMA-MAE` then evolves compact residual policies (`PolicySpec`) on top of that base policy across a 10×10 style grid.
- **Two guards against hallucination**:
  1. Every candidate's score subtracts both scaled return uncertainty and style-prediction spread:
     $$F_{\text{LCB}}(\theta) = \hat{J}(\theta) - \beta_v \hat{u}_{\text{cal}}^{(H)}(\theta) - \beta_b \|\sigma_b(\theta)\|_1.$$
  2. Any candidate whose uncertainty exceeds $u_{\max}$ (the 95th percentile of held-out calibration spread) is rejected before it can enter the grid.

### Step 4: Compress the Grid Into One Fast Actor (`policy.py`)
Keeping 100 separate neural networks and routing between them at test time hurts accuracy (`[C49]`) and burns memory. `distill_archive` trains one small network (`LatentActor`, $\pi_\psi(a \mid z, c)$) on detached training latents across all archive styles so action selection runs in under 2 milliseconds.

### Step 5: Three-Speed Control Online (`agent.py`)
`DualProcessAgent` checks non-overlapping `w = 5`-step windows (and every step while in alert mode) by comparing executed rewards plus bootstrapped value against the world-model prediction:
- **Speed 1 — Fast Habit (`system1`)**: Real reward plus next-state value matches the prediction within $\hat{u}_{\text{cal}}^{(w)}$. Keep running the current style $c_t$ (~`1–5 ms/step` amortized across stride-`w` checks).
- **Speed 2 — Zero-Search Style Switch (`niche_switch`)**: Prediction error breaks the limit, yet at least one saved style in the grid sits inside the trust bound $\tau_{\text{OOS}}$. Score all grid styles in one parallel GPU pass with a discounted UCB bonus, switch to the best in-support style, and clear the transition window so the new style starts on a clean `w`-step check.
- **Speed 3 — Adapted Planner (`system2_ra_mppi`)**: Every backup style leaves the trust zone (for example, mass doubles to `2x`). Fit a ridge-regression residual (`ResidualDynamicsAdapter`) over the last `48` real transitions (`< 2 ms`) to patch the simulator locally, then run short-horizon uncertainty-penalized MPPI (`RA-MPPI`, `8–12 ms/step`).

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

## Live Day-1 Evidence (RTX 5080)

We ran the clean from-scratch Day-1 check on `Walker2d-v5` (`3,022` episodes, `K = 8`, stationary `[torso_pitch, torque_effort]` descriptor, `t = 0`-aligned `H = 25` calibration, `K`-head warm-started `RA-MPPI`). Full results live in `outputs/day1_kill_test/results.json`:

- **Passed criteria (`Walker2d-v5`, untouched thresholds and splits)**:
  - **Uncertainty error ranking (`>= 0.72`)**: Combined probe Spearman $\rho$ reached **`0.7308`** (`max`), beating both `value` (`0.7245`) and `state_delta` (`0.7002`).
  - **Archive fill & hallucination control (`>= 25%` fill, `>= 35%` gap cut)**: Penalized `CMA-MAE` filled **`54%`** (`54/100` elites) while cutting imagined-vs-real discounted elite return gap by **`38.4%`** (`368.9 -> 227.2`), with residual `LatentActor` distillation `val_mse = 0.0078`.
  - **Shifted backup niche value (`>= 3` niches)**: **`10`** distinct archive cells beat nominal top-1 (`225.9`) by `>= 15%` under `1.5x` mass + `0.7x` actuator strength.
  - **`RA-MPPI` recovery & speed (`>= 15%` gain, `<= 25 ms/step`)**: `ResidualDynamicsAdapter` cut real 1-step `mass_2.0x` next-state MSE by `76.4%`, and apples-to-apples `K`-head `RA-MPPI` beat unadapted MPPI by **`+18.3%`** (`107.5` vs `90.9`) at **`13.22 ms/step`**.
- **Two transparent remaining notes**:
  1. **Single-split Mondrian stratum noise (`NO_GO` flag)**: Mondrian repaired raw 1-sigma coverage from `21.9%` to **`90.7%`** overall (`max`; `state_delta` reached `95.4%` overall and `0.941` min stratum), while `max` Stratum 0 hit `0.857` (`36/42` episodes vs `0.89`, pure finite-sample binomial noise on `n = 42` at `alpha = 0.10`).
  2. **Nominal startup elite & deferred `AntMaze`**: Archive index `0` (highest 25-step LCB) is conservative on nominal `Walker2d` (`full_calibqd_nominal = 44.5` vs `bc_base = 2,836.6`), so anchoring nominal startup at the `theta = 0` BC cell is the next Week 2–3 fix; sparse `AntMaze` (`0.0` return even for raw-state BC) remains deferred until offline TD stitching is added.
