# CalibQD Technical Design

**CalibQD: Conformal Value-Predictive Quality-Diversity Repertoires for Fast-Slow Sequential Control**

> **Status (`2026-12-23`)**: Complete `src/calibqd/` package built and verified (`46/46` tests pass, `ISOLATION_OK`, `calibqd check-env` and `verify-config` pass). Clean end-to-end `Walker2d-v5` validation (`outputs/walker2d_validation/results.json`) achieved **`overall_verdict = GO`** across all 4 criteria with untouched `datasets`, `splits`, and `validation_thresholds`: **C1 PASS** (`rms` `min_stratum_coverage = 0.971`, `probe_rho = 0.7338 >= 0.72`), **C2 PASS** (`fill = 0.630`, `gap_reduction = 64.7% >= 35%`), **C3 PASS** (`4` winning shifted niches), and **C4 PASS** (`RA-MPPI +25.97%` at `8.70 ms/step`). End-to-end `CalibQD` matched expert nominal BC (`5,856.8` vs `5,865.7`, `4.89 ms/step`) and beat both `bc_base` (`148.3`, `+115.3%`) and `direct_takeover` (`243.9`, `+30.9%` at `4.55` vs `9.43 ms/step`, `0.0%` S2) on `mass_1.5x_act_0.7x`. Ready for multi-seed locomotion and manipulation sweeps (`scripts/run_benchmark.py`) and `calibqd v0.1.0` packaging.

---

## 1. Thesis and Targeted Gaps

**One-sentence thesis**: Building a diverse skill archive inside an offline value-predictive world model under Mondrian conformal uncertainty, distilling it into one latent System 1 actor, and triggering zero-search niche switching before residual-adapted System 2 MPPI lets continuous controllers adapt to dynamics changes without millions of simulator rollouts or hallucinated archive optima.

- **Targeted verified gaps** (`doc/research_gaps.md`): `G-INT-04`, `G-INT-03`, `G-EA-01`, `G-EA-02`, `G-DM-02`, and `G-S1-01`.
- **Core problem**: Offline sequential control agents cannot afford millions of real rollouts (`QDax` `[C36]`, `pyribs` `[C37]`). Existing dynamics-model QD methods (`DA-QD` `[C86]`, `RF-QD` `[C87]`) search inside state-reconstruction models without uncertainty penalties or System 2 fallback. Raw ensemble spread ranks 100-step errors well (`rho = 0.90`) while severely under-covering true error (`4.6%` vs `68%` in `[C57]`), letting archive elitism pick hallucinated optima (`G-EA-01`).

---

## 2. Final Locked Method (With All Pre-Build Repairs)

### 2.1 Decision Model: Value-Predictive Ensemble + Detached State-Delta Anchor + Strict Offline Mondrian Scaling
1. **Value-predictive latent world model (`world_model.py`)**:
   - Encoder $z_t = E_\phi(s_t) \in \mathbb{R}^{d_z}$ and $K = 8$ latent transition, reward, auxiliary contact/velocity invariant, and hindsight-descriptor-conditioned value heads $\{(f_{\phi_k}, \hat{r}_{\phi_k}, \hat{y}_{\phi_k}^{\text{aux}}, V_{\phi_k}(\cdot, c))\}_{k=1}^K$.
   - Train offline on **multi-policy** `Minari` datasets (`3,000–7,223` episodes spanning conservative to aggressive gaits). Label each $H$-step trajectory segment with its realized behavioral descriptor $c(\tau_{t:t+H}) = b(\tau_{t:t+H}) \in \mathcal{B}$ via hindsight relabeling:
     $$\mathcal{L}_{\text{WM}}(\phi_k) = \mathbb{E}_{\tau \sim \mathcal{D}_{\text{train}}} \left[ \sum_{h=1}^{H} \gamma^{h-1} \left( V_{\phi_k}(\hat{z}_{t+h}^{(k)}, c(\tau)) - G_{t+h}(\tau) \right)^2 + \lambda_a \mathcal{L}_{\text{aux}}(\hat{z}_{t+h}^{(k)}, s_{t+h}) + \lambda_c \left\| \hat{z}_{t+h}^{(k)} - \text{sg}(E_\phi(s_{t+h})) \right\|_2^2 \right],$$
     with $\lambda_a = 0.2$, $\lambda_c = 0.1$, and stop-gradient $\text{sg}(\cdot)$.
2. **Detached state-delta uncertainty anchor & horizon-matched `rms` spread (`world_model.py`, `conformal.py`)**:
   - `[C57]` verified $\rho = 0.90$ error ranking on a state-dynamics ensemble, whereas `[C20]` shows state-reconstruction gradients hurt latent value planning. Train a detached lightweight $K = 8$ state-delta ensemble $\{\Delta \hat{s}_{\psi_k}(s_t, a_t)\}_{k=1}^K$ (`< 50 MB`) with zero gradient flow into $E_\phi$.
   - Over short online windows ($L \le w$), evaluate `ValueEnsemble` rewards and values along the $K$ detached `StateDeltaEnsemble` trajectories to obtain state-anchored value spread without long-horizon open-loop compounding; for $L > w$ ($H = 25$), keep latent value-head spread.
   - Compare `value`, `state_delta`, normalized `max`, and normalized quadrature `rms` ($\sqrt{(u_{\text{val}} / s_{\text{val}})^2 + (u_{\text{dyn}} / s_{\text{dyn}})^2}$) on `wm_val`; pick the highest-$\rho$ signal automatically (`rms` wins on validation, test, and probe ranking) and report all four.
3. **Strict single-stage offline Mondrian conformal scaling (`conformal.py`)**:
   - For horizon $L \in \{w, H\}$ ($w = 5$ online, $H = 25$ archive search), define action-conditioned $L$-step return mean $\bar{G}_{\text{WM}}^{(L)}$ and raw spread $u_{\text{raw}}^{(L)}$ across the $K = 8$ heads.
   - Sample one independent $L$-step slice per held-out calibration episode $\{\tau_i\}_{i=1}^m$ (`ConformalEDA` `[C12]`; $m = 453$ on `Walker2d`, zero pre-deployment simulator rollouts). Partition into $G = 4$ quantile-balanced return strata requiring $m_g \ge 40$ per stratum (pooling deterministically into $G = 3$ only if $m < 160$). Apply Beta-Binomial training-conditional PAC scaling (`pac_delta = 0.10`, Bonferroni across strata) on the short online horizon $w$ and standard finite-sample split conformal (`alpha = 0.10`) on the long archive horizon $H$, plus per-stratum dynamics RMSE limits (`dyn_rmse_thresholds_by_stratum`) and a calibrated step dynamics limit (`1.35 * q99`).
     $$e_i^{(L)} = \frac{\left| \bar{G}_{\text{WM}}^{(L)}(s_{t_i}, a_{t_i:t_i+L-1}, c_i) - \left( G_{t_i:t_i+L}^{\text{obs}} + \gamma^L \bar{V}_{\text{WM}}(s_{t_i+L}, c_i) \right) \right|}{\max\left( u_{\text{raw}}^{(L)}(s_{t_i}, a_{t_i:t_i+L-1}, c_i), \epsilon_{\text{floor}}^{(L)} \right)}, \quad \hat{u}_{\text{cal}}^{(L)} = \hat{q}_{1-\alpha, g}^{(L)} \cdot u_{\text{raw}}^{(L)}.$$
   - **Scope of guarantee**: Finite-sample false-alarm control holds on exchangeable offline trajectories. Under `CMA-MAE` search and test-time physics shifts, exchangeability breaks; there $\hat{u}_{\text{cal}}^{(H)}$ and $\hat{u}_{\text{cal}}^{(w)}$ act as scaled uncertainty triggers (`[C57]`, `SODA-MPC` `[C77]`).

### 2.2 Evolutionary Search: Decoupled-Prior Batched GPU `CMA-MAE` (`qd.py`)
- Decouple the nominal controller $\pi_{\text{nom}}$ (raw-state BC trained on top-return episodes for expert nominal speed) from the multi-behavior archive prior $\pi_{\text{prior}}$ (latent BC trained on all `simple+medium+expert` training episodes). Anchoring `CMA-MAE` residuals on $\pi_{\text{prior}}$ prevents collapse into a single descriptor corner and stops uncertainty Goodharting on identical $t = 0$ poses.
- Vectorize $P$-candidate $H$-step rollouts on GPU and pass batched NumPy fitness and descriptor arrays to `pyribs` `[C53]` `CMA-MAE` `[C38]` (`[-2, 2]` bounds, `residual_scale = 0.5`).
- Score each candidate policy $\theta$ with a lower-confidence-bound objective penalizing $H$-step return uncertainty and descriptor spread (`G-EA-01`):
  $$F_{\text{LCB}}(\theta) = \hat{J}_{\text{WM}}(\theta) - \beta_v \hat{u}_{\text{cal}}^{(H)}(\theta) - \beta_b \left\| \sigma_b(\theta) \right\|_1.$$
- Admit $\theta$ into archive $\mathcal{A}$ only when $\hat{u}_{\text{cal}}^{(H)}(\theta) \le u_{\max}$, setting $u_{\max}$ to the 95th percentile of $\hat{u}_{\text{cal}}^{(H)}$ on $\mathcal{D}_{\text{cal}}$.

### 2.3 Single-Actor Distillation & 3-Tier Dual-Process Control (`policy.py`, `agent.py`)
- Distill archive elites $\{(\theta_c, c)\}_{c \in \mathcal{A}}$ into one **latent** System 1 actor $\pi_\psi(a \mid z, c)$ taking detached encoder states $z_t = \text{sg}(E_\phi(s_t))$ (`DCG-MAP-Elites` `[C43]`, avoiding explicit routing drops `[C49]`). Nominal index `0` executes $\pi_{\text{nom}}$ directly.
- Monitor non-overlapping $w$-step windows using conformal TD residuals, conformal betting CUSUM, and per-stratum dynamics RMSE limits:
  1. **Fast System 1 (`system1`)**: run $\pi_{\text{nom}}$ (on nominal cell `0`) or the active distilled skill $\pi_\psi(a_t \mid z_t, c_t)$ with zero planning (`~2–6 ms/step` amortized).
  2. **Zero-Search Niche Switch (`niche_switch`)**: when the active policy violates conformal or dynamics bounds and at least one backup niche satisfies $\hat{u}_{\text{cal}}^{(w)} \le \tau_{\text{OOS}}$, score all archive cells in one parallel GPU pass. Under adapted dynamics, evaluate each cell over $2w$ adapted steps using horizon-normalized adapted rollout return $R_{2w} / (1 - \gamma^{2w})$ instead of stale nominal $V_{\text{nom}}(s, c)$, then pick the discounted-UCB winner (`G-EA-02`). After switching, monitor the active backup niche under the adapted model and allow rollback to $\pi_{\text{nom}}$ only once nominal dynamics RMSE returns within the calibration median.
  3. **System 2 Residual-Adapted Conformal MPPI (`system2_ra_mppi`)**: when all archive niches exceed $\tau_{\text{OOS}}$ or a switched niche fails under the adapted model, fit a diagonal-affine dynamics adapter ($g \odot \Delta \hat{s}_{\text{nom}} + b$, $g \in [0.2, 1.5]$) plus reward offset over the rolling buffer of the last $B = 48$ real transitions (`< 1 ms`), then run receding-horizon uncertainty-penalized MPPI with dispersion-scaled temperature (`~8–12 ms/step`).

---

## 3. Differentiation From Closest Prior Work

| Prior Paper / Repo | Core Method | Key Difference in `CalibQD` |
| :--- | :--- | :--- |
| `RF-QD` (`[C87]`) & `DA-QD` (`[C86]`) | State-dynamics world-model QD and online behavior selection. | No value-predictive loss, Mondrian conformal uncertainty penalty, single latent actor, or `RA-MPPI` fallback. |
| `SODA-MPC` (`[C77]`) & `SLS^2` (`[C79]`) | Always-on conformalized ensemble / latent MPC. | Runs MPC every step with no QD repertoire or `< 1 ms` niche switching. |
| `Calibrating WAMs` (`[C83]`) | Binary TD judgment token triggering System 2 takeover on one policy. | Uses one policy without QD backup niches or Mondrian horizon scaling. |
| `VPFlow` (`[C20]`) | Value-predictive world model + single-policy noise search. | Single policy with no conformal uncertainty filtering or QD archive. |
| `Right Ranking, Wrong Scale` (`[C57]`) | Shows RWM-U raw 1-sigma coverage collapses (`4.6%`). | `CalibQD` fixes scale collapse via paired Mondrian `(w, H)` scaling and couples it to QD + `RA-MPPI`. |
| `BOP-Elites` (`[C40]`) | $O(N^3)$ GP surrogates for black-box QD. | `CalibQD` uses $O(N)$ conformalized neural ensembles for high-dimensional control. |
| `QDOS` (`[C48]`) & `DCG-MAP-Elites` (`[C43]`) | Offline QD skills or descriptor-conditioned distillation. | No world-model uncertainty penalties, conformal residual trigger, or `RA-MPPI`. |
| `pyribs` `[C53]` & `tdmpc2` `[C55]` | Standalone QD library (`pyribs`) or always-on MPC (`tdmpc2`). | `CalibQD` releases decoupled `MondrianEnsembleCalibrator` + `UncertaintyCMAMAE` (`pyribs` plug-in) + `DualProcessAgent`. |

---

## 4. Verification Plan, Hardware, and 8-Week Roadmap

### 4.1 Verified Local Stack & Multi-Policy `Minari` Suite
- **Machine**: Windows 11, `uv` with local `cpython-3.12.12`, NVIDIA RTX 5080 Laptop GPU (`16 GB` / `~14.8 GB` usable VRAM, Blackwell `sm_120`). Install PyTorch from `--index-url https://download.pytorch.org/whl/cu130` (never CPU-only default PyPI Windows wheel), plus `ribs>=0.12.2`, `minari>=0.6.0`, `gymnasium-robotics>=1.4.3`, `mujoco>=4.2.0`. Peak VRAM: `< 2 GB`.
- **Verified `farama-minari` datasets** (80% train / 15% $\mathcal{D}_{\text{cal}}$ / 5% offline held-out; `m_g = 112–270 >= 40` at `G = 4`):
  1. `mujoco/walker2d/{simple,medium,expert}-v0` (`3,022` eps with `len >= 25`) — active Day-1 target.
  2. `mujoco/hopper/{simple,medium,expert}-v0` (`4,365` eps) and `halfcheetah/{simple,medium,expert}-v0` (`3,000` eps) — next dense-reward locomotion targets.
  3. `D4RL/pen/cloned-v2` (`3,736` eps) — manipulation target (`AdroitHandPen-v2`).
  4. `D4RL/antmaze/umaze-diverse-v2` (`7,184` eps) — **deferred**: Day-1 testing confirmed `0.0` return even for standalone raw-state BC (`5/5` episodes), showing sparse maze stitching requires offline TD learning (IQL/HER) instead of MC returns.

### 4.2 Validation Suite Results (RTX 5080 — Verdict: `GO`)
Original locked thresholds (`configs/walker2d_validation.json`, `datasets`, `splits`, and `validation_thresholds` unchanged):
- **Go (all 4 required)**:
  1. Offline Mondrian coverage `>= 0.89` across all `G = 4` strata AND uncertainty head reaches Spearman `rho >= 0.72` across held-out, random off-support, and shifted-physics (`1.5x` mass, `0.7x` actuator) rollouts.
  2. `u_max` keeps `>= 25%` archive fill over `CMA-MAE` iterations while cutting imagined-vs-real elite return gap by `>= 35%` vs. unpenalized `CMA-MAE`.
  3. At least `3` distinct archive cells beat the nominal top-1 elite by `>= 15%` return under perturbed MuJoCo physics.
  4. `RA-MPPI` beats unadapted OOS MPPI by `>= 15%` return under `2.0x` mass at `<= 25 ms/step`.
- **Verified results (`outputs/walker2d_validation/results.json`, `Walker2d-v5`, `K = 8`, `seed = 42`, `678.8s`)**:
  - **Criterion 1 (Calibration & Ranking — PASS)**: `rms` selected on `wm_val` (`0.4601`), achieving **`combined_probe_spearman_rho = 0.7338`** (`>= 0.72`, beating `max = 0.7109`, `state_delta = 0.7003`, `value = 0.6886`), **`mondrian_min_stratum_coverage = 0.9706`** (`>= 0.89`), and `mondrian_overall_coverage = 0.9801` (repairing `raw_1sigma_coverage = 0.5166` with the tightest `mean_calibrated_bound = 10.15`).
  - **Criterion 2 (Archive Quality — PASS)**: `qd_penalized_fill = 0.630` (`63` elites `>= 25%`), `penalized_elite_discounted_gap = 142.64` vs `unpenalized = 404.02` (**`elite_gap_reduction = 64.7% >= 35%`**), `distill_final_val_mse = 0.0106`.
  - **Criterion 3 (Shifted Niches — PASS)**: **`4`** distinct archive cells beat nominal top-1 (`293.49`) by `>= 15%` under `mass_1.5x_act_0.7x`.
  - **Criterion 4 (`RA-MPPI` — PASS)**: `RA-MPPI` beat unadapted OOS MPPI by **`+25.97%`** (`316.57` vs `251.32`) on `mass_2.0x` at **`8.70 ms/step`** (`<= 25 ms`).
  - **End-to-End Control**: `full_calibqd_nominal = 5,856.8` (`99.85%` of `bc_base = 5,865.7`, `4.89 ms/step`, `0.85%` S2). On `mass_1.5x_act_0.7x`, `full_calibqd_shifted = 319.3 ± 12.7` (`4.55 ms/step`, `0.0%` S2, 3 niche switches) beat both `bc_base` (`148.3 ± 170.6`, `+115.3%`) and `direct_takeover` (`243.9 ± 168.0`, `+30.9%` at `2.07x` lower latency).
- **8-Baseline × 10-Regime Single-Seed Check (`outputs/walker2d_validation/benchmark_spot_check.json`, `seed = 42`, `2` eval eps/regime)**:
  - Among nominal-preserving agents (`> 5,200` nominal), `calibqd` led the 9-shift mean (`352.5` at `6.7 ms/step`, `4.5%` S2) over `direct_takeover` (`338.3` at `12.3 ms/step`, `35.9%` S2), `bc_base` (`334.8`), `unadapted_oos_mppi` (`306.6`), and `multi_policy_router` (`240.6`), winning `mass_2.0x` (`305` vs `27`), `knee_locked_0.0x` (`196` vs `123`), and `sudden_right_leg_weak_t150` (`957` vs `894`).
  - Always-on MPC (`always_on_mpc`, `soda_mpc_style`, `always_on_ra_mppi`) dropped nominal return to `736.9–1,373.7` at `28.4–34.8 ms/step` (`4.3–6.7x` slower than `calibqd`).

### 4.3 Updated Execution Path (`2026-12-23` -> Submission)
- **Completed (`Dec 23`)**: Full `src/calibqd/` package, `46/46` passing tests, `ISOLATION_OK`, clean `Walker2d-v5` **`GO`** validation across all 4 criteria, mid-episode MuJoCo fault fix, and 8-baseline × 10-regime single-seed check.
- **Next (Multi-Seed Benchmarks)**: Run 6–10 seeds across `walker2d`, `hopper`, `halfcheetah`, and `pen` (`scripts/run_benchmark.py --config configs/phase2_pilot.json --uncertainty-source rms --perturbation-suite all --resume`), compute bootstrapped 95% CIs and paired permutation tests, and generate the 3-panel hero figure.
- **Packaging & Submission**: Release `calibqd v0.1.0` on PyPI and GitHub (`MondrianEnsembleCalibrator` + `UncertaintyCMAMAE` independent of MuJoCo/Minari), draft the 9-page paper + appendix with every figure checked against raw JSONs, and target **RLC 2027** (~March 2027) or **NeurIPS 2027** (~May 2027).

---

## 5. Verified Sources (`[C57]`–`[C104]`)

Citations `[C11]`–`[C55]` live in `doc/research_gaps.md`.

| Citation ID | Title | Authors & Year | Canonical URL / ID | Source Type | Verified Claim |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `[C57]` | Right Ranking, Wrong Scale: Reproducing the Robotic World Model's Dynamics Model and Testing the Uncertainty of Its Follow-up | Joyjeet Singh, 2026 | https://arxiv.org/abs/2611.02699 | arXiv preprint | Shows RWM-U ensemble disagreement ranks 100-step rollout errors (`rho = 0.90`) while raw 1-sigma coverage collapses (`4.6%` vs `68%`). |
| `[C70]` | Farama-Foundation/Minari | Farama Foundation contributors, 2023-2026 | https://github.com/Farama-Foundation/Minari | GitHub repository | Standard Python format and reference datasets for offline reinforcement learning (~1,716 stars). |
| `[C77]` | Safe, Out-of-Distribution-Adaptive MPC with Conformalized Neural Network Ensembles | Jose Leopoldo Contreras, Ola Shorinwa, Mac Schwager, 2024 | https://arxiv.org/abs/2406.02436 | arXiv preprint | Presents SODA-MPC, scaling neural ensemble covariance via conformal prediction to trigger reachability fallback MPC on OOD states. |
| `[C78]` | Safety Beyond the Training Data: Robust Out-of-Distribution MPC via Conformalized System Level Synthesis | Anutam Srinivasan, Antoine Leeman, Glen Chou, 2026 | https://arxiv.org/abs/2602.12047 | arXiv preprint | Uses weighted conformal prediction with state-control covariance to tighten constraints in SLS-based nonlinear MPC. |
| `[C79]` | Pixels to Proofs: Probabilistically-Safe Latent World Model Control via Parallel Conformal Robust MPC | Devesh Nath, Anutam Srinivasan, Haoran Yin, Ruitong Jiang, Jeffrey Fang, Glen Chou, 2026 | https://arxiv.org/abs/2606.15594 | arXiv preprint | Applies conformal prediction to latent world-model errors and latent constraint checkers inside GPU-accelerated SLS MPC. |
| `[C80]` | Noise-Informed Conformal Prediction for Trajectory World Models | Fujie Zhang, Yandong Luo, Yuchen Wang, Chuchu Chen, Lu Gan, Huajie Shao, 2026 | https://openreview.net/forum?id=MOhxeUi4ON | OpenReview (IEEE IROS 2026 Workshop) | Augments trajectory conformal errors with state-estimator noise covariances for finite-sample marginal coverage. |
| `[C81]` | Conformal Orbit-Valid Trust Horizons for Equivariant World Models | Hongbo Wang, 2026 | https://arxiv.org/abs/2606.24946 | arXiv preprint | Scales multi-step latent world-model trust horizons with split-conformal factors across symmetry orbits. |
| `[C82]` | AdaReP:Adaptive Re-Planning under Model Mismatch for Neural World-Model Predictive Control | Yutian Cheng, Xiaojian Ma, Xianhao Wang, Min Yang, Rongpeng Su et al., 2026 | https://arxiv.org/abs/2606.23079 | arXiv preprint | Modulates MPC replanning cadence online from rollout deviation and dynamics sensitivity without retraining. |
| `[C83]` | Calibrating World Action Models: From Adaptive System 2 Takeover to Self-Evolution | Wenhao Li, Yu Han, Xiu Su, Dehao Wu, Keke Huang et al., 2026 | https://arxiv.org/abs/2611.30188 | arXiv preprint | Trains a binary TD judgment token on frozen world action models to trigger adaptive System 2 takeover and self-distillation. |
| `[C84]` | Valdi: Value Diffusion World Models | Christopher Lindenberg, Kashyap Chitta, 2026 | https://arxiv.org/abs/2607.00917 | arXiv preprint | Combines end-to-end online MPC training with latent diffusion dynamics models for fast uncertain-future planning. |
| `[C86]` | Dynamics-Aware Quality-Diversity for Efficient Learning of Skill Repertoires | Bryan Lim, Luca Grillotti, Lorenzo Bernasconi, Antoine Cully, 2021 | https://arxiv.org/abs/2109.08522 | arXiv preprint | Introduces DA-QD, training a deep dynamics model to run QD search in imagination with 20x higher sample efficiency. |
| `[C87]` | Learning to Walk Autonomously via Reset-Free Quality-Diversity | Bryan Lim, Alexander Reichenbach, Antoine Cully, 2022 | https://arxiv.org/abs/2204.03655 | arXiv preprint | Extends DA-QD with an imagined-repertoire behavior selector for reset-free autonomous locomotion. |
| `[C104]` | Kit115/ValueDiffusionWorldModels | Christopher Lindenberg, 2026 | https://github.com/Kit115/ValueDiffusionWorldModels | GitHub repository | Official PyTorch implementation of Valdi Value Diffusion World Models (~8 stars). |
