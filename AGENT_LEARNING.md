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

- **L-15 | Decouple the expert nominal policy (`pi_nom`) from the multi-behavior QD prior (`pi_prior`)**
  - Training `BaseBCPolicy` on the top `20%–30%` raw-state episodes lifts nominal `Walker2d` return from `~354` to `5,865.7`, but collapses to one brittle mode (`148.3` on `mass_1.5x_act_0.7x`).
  - Anchoring `CMA-MAE` residuals directly on that narrow expert prior traps QD in one descriptor corner (`fill = 0.30`) and triggers ensemble-uncertainty Goodharting on near-identical `t = 0` poses (`elite_gap_reduction = -6.5%`).
  - Keeping `pi_nom` for System-1 nominal execution while anchoring QD and `LatentActor` on a full-dataset latent prior (`pi_prior` trained on `simple+medium+expert`) restores `fill = 0.63`, `elite_gap_reduction = 64.7%`, and `4` shifted winning niches while keeping `99.85%` nominal parity (`5,856.8` vs `5,865.7`).

- **L-16 | Match value-spread computation to horizon length (`L <= w` state-anchored, `L > w` latent) and combine via `rms` quadrature**
  - Over short online windows (`L <= online_window = 5`), evaluating `ValueEnsemble` rewards and values along `StateDeltaEnsemble` trajectories and combining normalized spreads via `hypot` (`rms`) lifts `wm_val` Spearman `rho` (`0.4294 -> 0.4601`), `combined_probe_spearman_rho` (`0.7078 -> 0.7338 >= 0.72`, beating `value = 0.6886`, `state_delta = 0.7003`, and `max = 0.7109`), and `min_stratum_coverage` (`0.971`) with the tightest mean bound (`10.15`).
  - Extending state-anchored value spread to `H = 25` open-loop QD rollouts compounds state-space noise by `12.8x` (`val_ref: 3.37 -> 43.04`) and drops `elite_gap_reduction` from `64.7%` to `11.8%`. Restricting state-anchored value spread to `L <= online_window` (and using latent value-head spread for `L > online_window` in both `world_model.py` and `qd.py`) preserves both short-horizon ranking and long-horizon hallucination suppression, with `beta_val = 2.0` matching the `L_2` `rms` norm scale.

- **L-17 | Drop stale nominal `V_nom` during adapted niche selection and rescale adapted multi-step rewards**
  - Under dynamics shift, `ResidualDynamicsAdapter` adapts 1-step dynamics and reward offset while `V_nom(s, c)` stays fixed to nominal physics. On `mass_1.5x_act_0.7x`, `0.5 * V_nom` (`153–207`) outweighed adapted 10-step rollout rewards (`3.5–14.0`) by `15x` and picked a falling niche (`torso_angle = -0.93 rad`, real return `1.5`, `full_calibqd_shifted = 3.8`).
  - Scoring adapted niches by `R_{2w} / (1 - gamma^{2w})` removes stale `V_nom` bias while matching calibrated return-uncertainty units without extra hyperparameters, lifting `full_calibqd_shifted` from `3.8` to `319.3 ± 12.7` (`+115.3%` over `bc_base = 148.3`, `+30.9%` over `direct_takeover = 243.9` at `4.55` vs `9.43 ms/step` and `0.0%` S2).

- **L-18 | Monitor switched niches under the adapted model and verify nominal dynamics before rollback**
  - Evaluating a switched backup niche against the unadapted nominal world model causes immediate self-preemption under persistent shift, while rolling back after adapted-clean windows without checking nominal dynamics (`mean_dyn_rmse <= median(stratum_dyn_errs)`) causes repeated ping-pong switching.
  - Per-stratum dynamics thresholds (`dyn_rmse_thresholds_by_stratum`) plus a calibrated single-step dynamics limit (`1.35 * q99`) eliminate nominal false alarms on fast expert gaits (`0.0%` nominal switch rate) while preserving fast detection under sudden faults.

- **L-19 | Never call `mujoco.mj_setConst(model, data)` on live `data` mid-episode**
  - Calling `mujoco.mj_setConst(model, data)` during a mid-episode mass change resets `data.qpos` back to `model.qpos0` (a `3.48 m` teleport on `Walker2d`), terminating `sudden_mass_2.0x_t150` at step 151 (`589.5` for all agents).
  - Run `mujoco.mj_setConst(model, mujoco.MjData(model))` on a scratch `MjData` and refresh live kinematics with `mujoco.mj_forward(model, data)` (`sudden_mass_2.0x_t150` recovers to `918–919`).

- **L-20 | Windows WDDM kernel-launch overhead dominates RTX 5080 runtime; use strict-FP32 manual CUDA Graphs and 5-stage DAG checkpoints**
  - Profiling `always_on_ra_mppi.act()` and `observe_transition()` on Windows 11 + RTX 5080 (`torch 2.14.1+cu130`) showed `95.5%` host/WDDM launch and `cudaStreamSynchronize` overhead (`935` kernel launches + `7` syncs/step in MPPI; `90` launches + `9` syncs/step in `observe_transition()`, `~10.5%` hidden wall time on `HalfCheetah`).
  - Tested and rejected on Windows Blackwell: `torch.compile` (`inductor` crashes with `TritonMissing`; `cudagraphs` raises `RuntimeError`; `aot_eager` runs `0.89×`), `torch.inference_mode()` (`~0.85×`), `TF32` (`0.86–0.91×` and drifts `1.79e-2`), `AMP` (`0.37–0.56×` and drifts `4.56e-1`), CPU small-batch inference (slower than CUDA Graphs and drifts MuJoCo trajectories), and `baddbmm`/`addcmul` FMA (`3e-5`–`6e-5` ULP drift vs `bmm + add`).
  - Manual strict-FP32 `torch.cuda.CUDAGraph` (with RNG calls outside capture, side-stream warmup, pre-allocated GPU constant buffers, and `_graph_version` invalidation), `ResidualDynamicsAdapter` ring buffers + `_dirty` / cached `normalized_drift` + lazy `nom_r`, raw-state `encode()` bypass, `MondrianTable` cached quantiles, precomputed distillation targets, and `calibqd.checkpoints` 5-stage SHA-256 caching cut cold 1-seed `Walker2d-v5` wall time from `25.33 min` to `3.65 min` script body (`3.84 min` process wall, `6.6–6.9×` end-to-end; `11.66×` pure eval `act()`), with `0.000e+00` bit-exact Gate-3 tensors and `0` closed-loop MuJoCo mode flips across `24/24` cells.

- **L-21 | Guard cyclic GC around CUDA Graph capture and evict external-module graph caches via `weakref`**
  - Across multi-seed sequential runs on Windows Blackwell (`torch 2.14.1+cu130`), cyclic Python GC finalizing a previous seed's `CUDAGraph` inside a new `with torch.cuda.graph(...)` capture calls `CUDAGraph::reset()` during stream capture (`cudaStreamCaptureStatusInvalidated`). Wrapping all 6 capture sites in `cuda_graph_capture_guard()` (`gc.collect()` before capture + pausing GC during capture) plus per-seed `gc.collect()`/`torch.cuda.synchronize()`/`torch.cuda.empty_cache()` eliminated capture crashes across 24 sequential seeds.
  - Keying `world_model._eval_graph_cache` on `id(policy_mod)` alone risks `CUDA_ERROR_ILLEGAL_ADDRESS` when a shared `world_model` evaluates sequential variants whose earlier `LatentActor` was freed and its Python `id()` reused. Checking `weakref.ref` identity + `weakref.finalize(..., cache.pop, key, None)` and clearing `wm._eval_graph_cache` between ablation variants prevents stale-pointer replays.

- **L-22 | 4-task × 6-seed transfer (`outputs/benchmarks_v2/`) and post-hoc switch-gate findings**
  - Beta-Binomial Mondrian PAC (`w=5`, `rms` quadrature) lifts simultaneous `min_g >= 0.90` coverage across `4 tasks × 5 seeds` from `1/20` (Split Conformal) to `15/20` (`13/15` locomotion) with the tightest PAC half-width on `4/4` tasks, and Proposition 2 adapted scoring (`eta=0.0`) beats every `eta > 0` on `Walker2d` (`145.1 -> 45.0`) and `Hopper` (`146.2 -> 75.2`).
  - Online, `CalibQD` cuts shifted System 2 usage `4.9×` vs `Direct Takeover` (`6.5%` vs `31.9%`), runs `2.1–5.1×` faster than always-on MPPI, beats all always-on MPPI baselines on `AdroitHandPen-v2` (`100.7%` nominal parity), and wins severe faults (`Walker2d mass_2.0x`, `Hopper leg_locked_0.0x`), yet trails `bc_base` and `Direct Takeover` on pooled shifted return (`p_Holm <= 0.0017`). A post-hoc `switch_margin = 1e-6` check across all 24 seeds improves shifted return on `4/4` tasks (`PoI = 0.71`) yet does not close the gap, showing that 10-step adapted UCB over broad `pi_prior` backups legitimately outscores narrow `pi_nom` even when long-horizon return favors staying on `pi_nom` or escalating to `RA-MPPI`.
