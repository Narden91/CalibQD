# Agent Learnings (`AGENT_LEARNING.md`)

Concrete discoveries kept for `CalibQD` development.

- **L-01 | Primary-API ID checks stop snippet hallucinations**
  - Always query `export.arxiv.org`, `api.crossref.org`, or `api.github.com` directly (`&max_results=50` on arXiv batch calls) before adding any citation.

- **L-02 | Explicit routing across separate teachers hurts accuracy; distill into one latent actor**
  - `EvoDRL` `[C49]` drops `-1.55 pp` under explicit multi-teacher routing, and uncalibrated confidence routers fail on out-of-domain inputs `[C11]`. `CalibQD` distills archive skills into one detached-latent actor $\pi_\psi(a \mid z, c)$ (`[C43]`) guarded by episode-clustered conformal scaling (`[C12]`).

- **L-03 | Value-predictive planning and state-dynamics error ranking pull in different directions**
  - `VPFlow` `[C20]` shows state-reconstruction gradients can hurt latent value planning, while `[C57]` verified $\rho = 0.90$ error ranking (with `4.6%` raw 1-sigma coverage) on a state-dynamics ensemble. Keep a detached lightweight state-delta ensemble (`K = 8` in `configs/walker2d_validation.json`) alongside the value-predictive planner and compare $u_{\text{val}}$, $u_{\text{dyn}}$, and normalized max during validation.

- **L-04 | Match calibration horizon to search horizon and keep offline calibration single-stage**
  - Calibrate paired Mondrian tables $\hat{q}_{1-\alpha, g}^{(w)}$ (`w = 5`) and $\hat{q}_{1-\alpha, g}^{(H)}$ (`H = 25`) once on full offline $\mathcal{D}_{\text{cal}}$ with $m_g \ge 40$ per stratum (`G = 3` fallback if `m < 160`). Avoid circular imagined-return recalibration or pre-deployment simulator rollouts that break offline parity with `QDOS` and `DA-QD`.

- **L-05 | Adapt dynamics online when System 2 triggers out of support**
  - Calling MPPI inside an unadapted out-of-support world model invites optimizer exploitation. `RA-MPPI` fits a rolling-buffer ($B = 48$) ridge dynamics residual (`< 2 ms`) before running uncertainty-penalized MPPI.

- **L-06 | Verified Windows 11 + RTX 5080 stack and `farama-minari` dataset splits**
  - Default PyPI `torch` on Windows is CPU-only; always install from `--index-url https://download.pytorch.org/whl/cu130` inside a `uv` Python `3.12` venv (Blackwell `sm_120`, `~14.8 GB` usable WDDM VRAM).
  - `mujoco/halfcheetah/medium-replay-v0` returns HTTP 404 and `D4RL/pen/human-v2` has only 25 episodes. Use verified multi-policy datasets: `mujoco/walker2d/{simple,medium,expert}-v0` (`3,061` eps), `mujoco/hopper/{simple,medium,expert}-v0` (`4,365` eps), `D4RL/antmaze/umaze-diverse-v2` (`7,223` eps), and `D4RL/pen/cloned-v2` (`3,736` eps).

- **L-07 | Batch ensemble heads (`torch.bmm`) and keep sampling on GPU**
  - Serial Python loops over `K = 5` heads + NumPy slicing took `3,317.5 ms/step` (`282.4 ms/batch`) on RTX 5080. Vectorized `EnsembleMLP` + `FastHorizonSampler` cut this to `65.59 ms/step` (`50.6x`) and `1.16 ms/batch` (`243x`).

- **L-08 | Fit train-only target/obs normalizers before training `ValueEnsemble`**
  - Unnormalized `Walker2d` MC returns (`G ~ 500`) stalled MSE training (`val_wm = 75,935.95`, `value` `probe_rho = -0.512`). Train-only `set_normalizers(...)` buffers dropped `val_wm` to `0.0192`, raised `value` `probe_rho` to `+0.41`–`+0.49`, and cut penalized elite return gap by `31.4%`–`44.5%`.

- **L-09 | Day-1 live empirical findings (`NO_GO` bottlenecks to solve next)**
  - **Conformal + `RA-MPPI` work as designed**: Mondrian repaired raw 1-sigma coverage (`33.8% -> 94.0%` `Walker2d`, `22.3% -> 89.1%` `AntMaze`), stride-`w` checks with window flush cut nominal latency from `23.4 ms` to `4.9 ms`, and `RA-MPPI` beat unadapted MPPI on `mass_2.0x` at `11.0 ms/step`.
  - **Four real failure modes need algorithmic upgrades**:
    1. Averaging short-horizon (`H = 25`) descriptors across 32 mixed start states collapses `b_hat` toward the mean (`8%`–`15%` fill even unpenalized).
    2. Single-window `alpha = 0.10` alarms still fire ~`8%` nominal switches on `Walker2d`, destabilizing bipedal walking (`310.9` vs `3,476.8` BC base); require multi-window confirmation or tighter nominal triggers.
    3. `K = 5` ensembles separate in-support from OOS cleanly (`5x` spread ratio) but have noisy within-regime rank order (`probe_rho = 0.51` `Walker2d`, `0.62`–`0.71` `AntMaze`).
    4. Sparse `AntMaze_UMaze-v4` returns `0.0` even for standalone raw-state BC (`val_mse = 0.1402`, 5/5 episodes `0.0`); undirected `umaze-diverse-v2` requires offline TD value stitching (IQL / HER), not MC returns. Removed from the Day-1 MC-return kill test until TD stitching is implemented.

- **L-10 | Prune speculative ablations and unused helpers early**
  - Removed unused `OnlineACITracker`, `calibrate_from_slices`, slow `sample_horizon_batch`, dead `_score_mppi_batch`, zero-caller `ValueEnsemble`/`StateDeltaEnsemble` methods, disabled `prior_heads`/`_bootstrap_mask` code, and duplicated script/router helpers to keep `src/calibqd/` small and readable.

- **L-11 | Five controlled ablations that resolved the `Walker2d` Day-1 bottlenecks**
  - **Align `H`-step calibration start states with QD start states**: Calibrating `H = 25` on mid-episode cruising slices (`dyn_ref = 0.086`, `u_max = 24.0`) dumped `100%` of real `t = 0` episodes into Stratum 0 and rejected `57.8%` of real offline trajectories (`pen_fill = 0.14`). Calibrating `H = 25` at `t = 0` (`start_at_zero=True`) with a stationary `[torso_pitch, torque_effort]` descriptor lifted `pen_fill` to `0.54` (`54` elites) with `38.4%` elite gap reduction and `10` winning shifted niches.
  - **Keep a shared encoder + pure epistemic MSE (`K = 8`)**: Gaussian NLL aleatoric variance bloated raw spread `9x` (`1.67 -> 14.92`), independent per-head encoders hurt `bc_base` (`3,477 -> 122`) and ID spread, and large randomized priors (`0.5`) lowered OOS/ID contrast. A shared encoder with `K = 8` heads and true multi-step `K`-head state trajectory divergence (`[C57]`) achieved `val_wm = 0.0189` and `probe_rho = 0.7308` (`max` beating `value = 0.7245` and `state_delta = 0.7002`).
  - **Keep `K`-head state-space dynamics uncertainty inside `RA-MPPI`**: Collapsing adapted MPPI to a 1-trajectory mean state removed the dynamics uncertainty penalty and invited optimizer exploitation (`-40.5%` even though `ResidualDynamicsAdapter` cut 1-step `mass_2.0x` MSE by `76.4%`). Rolling out all `K = 8` state trajectories independently with strong early-buffer damping (`ridge_lambda = 10.0`) and System-1 warm-starting flipped apples-to-apples `RA-MPPI` to `+18.3%` (`107.5` vs `90.9` at `13.22 ms/step`).
  - **Bound QD parameter vectors and embed descriptors**: Adding `[-2.0, 2.0]` emitter bounds and a 32-D `desc_embed` in residual `LatentActor` cut `distill_val_mse` from `0.069` to `0.0078`.
  - **Next open item**: Top-LCB archive elite `0` (`H = 25` score) starts slow on nominal `Walker2d` (`full_calibqd_nominal = 44.5` vs `bc_base = 2,836.6`); anchor nominal startup on the `theta = 0` BC archive cell in Week 2–3.

- **L-12 | Horizon-selective Beta-Binomial PAC fixes finite-sample stratum coverage without crushing `H = 25` diversity**
  - With `m_cal = 453`, `G = 4` (`m_g ≈ 113`), and `n_test = 151`, marginal split conformal (`alpha = 0.10`) has `P(min_g cov_g >= 0.89) ≈ 0.135`. Log-space Beta-Binomial PAC calibration (`pac_delta = 0.10`, Bonferroni `delta / len(groups)`) raised `Walker2d` `max` `min_stratum_coverage` from `0.857` to `0.950` (`98.7%` overall).
  - Applying PAC to `H = 25` suppressed `CMA-MAE` shifted niche diversity (`shifted_winning_niches: 4 -> 1`), whereas applying PAC only to `online_window` (`use_pac=(horizon == w)`) kept `H = 25` at `fill = 0.70`, `gap_reduction = 0.660`, and `shifted_winning_niches = 4`.

- **L-13 | Diagonal-affine dynamics scaling + dispersion-scaled MPPI temperature fix closed-loop blowup**
  - Raw linear `[s, a, 1]` ridge adaptation cut 1-step `mass_2.0x` MSE by `30.2%` yet worsened 5-step closed-loop MSE (`0.895 -> 1.100`; standardized `2.743`) due to unstable state-feedback eigenvalues, and `mppi_temperature = 0.5` on unnormalized returns collapsed MPPI to a 1-sample argmax (`20.5` return).
  - Diagonal affine scaling (`g * delta_nom + b`, `g` clamped to `[0.2, 1.5]`) cut 5-step `mass_2.0x` MSE by `28.5%` (`0.895 -> 0.640`) with zero `linalg.solve` cost, and scaling MPPI temperature by `max(scores.std(), 1.0)` eliminated MPPI crashes.
  - Because `DualProcessAgent` now starts on `bc_base` (`use_base_on_nominal=True`), `UnadaptedOOSMPPIBaseline` inherits the same `bc_base` warm-start (`250.68` vs `241.29` on `mass_2.0x`, `-3.7%`), keeping Criterion 4 `NO_GO` even though full `CalibQD` (`allow_niche_switch=True` with single-switch escalation to `RA-MPPI`) gained `+15.0%` over `bc_base` on `mass_1.5x_act_0.7x` (`273.23` vs `237.66`).

- **L-14 | Multi-seed ablation finding (`walker2d`, `hopper`, `halfcheetah`, 6 seeds each): `CalibQD` beats always-on MPC, while `DirectTakeover` often beats `niche_switch` under strong `bc_base`**
  - Always-on MPC (`always_on_mpc`, `soda_mpc_style`, `always_on_ra_mppi`) failed across all 3 tasks without System-1 warm-starts (`-3.5..+2.6` `walker2d`, `4.5..6.9` `hopper`, `-233.2..-47.8` `halfcheetah` at `18.9–33.3 ms/step`), losing to `calibqd` (`p = 0.0338` on 14/18 task-shift cells at `3.6–8.3 ms/step`).
  - Once `bc_base` (`theta = 0`) anchors nominal startup, `w = 5` `niche_switch` into distilled `LatentActor` skills introduces switching risk: `direct_takeover` (`S1 -> RA-MPPI`) beat `calibqd` on `walker2d` (`634.1` vs `406.4` nominal; `310.9` vs `128.5` `mass_2.0x`, `p = 0.0338`), `hopper` (`1169.5` vs `977.3` nominal, `p = 0.0338`; `698.8` vs `529.0` `mass_0.5x`, `p = 0.0338`), and `halfcheetah` (`270.2` vs `94.7` `friction_0.5x`), while `calibqd` only edged ahead on `hopper mass_2.0x` (`318.0` vs `314.1`) and `walker2d mass_0.5x` (`363.6` vs `306.2`).
