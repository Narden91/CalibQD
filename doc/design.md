# CalibQD Technical Design

**CalibQD: Conformal Value-Predictive Quality-Diversity Repertoires for Fast-Slow Sequential Control**

> **Status (`2026-12-20`)**: Complete `src/calibqd/` package built and verified (`7/7` tests in `22.91s`, `ISOLATION_OK`). Clean Day-1 `Walker2d-v5` verification (`outputs/day1_kill_test/results.json`) passed **Criteria 2, 3, 4, and `probe_rho = 0.7308 >= 0.72`** (`max` overall Mondrian coverage `90.7%`, `state_delta` min stratum `0.941`; single-split `max` Stratum 0 `0.857` on `n = 42` at `alpha = 0.10` left the strict flag at `NO_GO`). Ready for multi-seed baseline runs once nominal startup anchors on the `theta = 0` BC cell.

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
2. **Detached state-delta uncertainty anchor (`world_model.py`)**:
   - `[C57]` verified $\rho = 0.90$ error ranking on a state-dynamics ensemble, whereas `[C20]` shows state-reconstruction gradients hurt latent value planning. Train a detached lightweight $K = 8$ state-delta ensemble $\{\Delta \hat{s}_{\psi_k}(s_t, a_t)\}_{k=1}^K$ (`< 50 MB`) with zero gradient flow into $E_\phi$.
   - Compare $u_{\text{val}}$, $u_{\text{dyn}}$, and normalized $\max(u_{\text{val,cal}}, u_{\text{dyn,cal}})$ on validation; keep the highest-$\rho$ signal as default and report all three as an ablation.
3. **Strict single-stage offline Mondrian conformal scaling (`conformal.py`)**:
   - For horizon $L \in \{w, H\}$ ($w = 5$ online, $H = 25$ archive search), define action-conditioned $L$-step return mean $\bar{G}_{\text{WM}}^{(L)}$ and raw spread $u_{\text{raw}}^{(L)}$ across the $K = 8$ heads.
   - Sample one independent $L$-step slice per held-out calibration episode $\{\tau_i\}_{i=1}^m$ (`ConformalEDA` `[C12]`; $m = 450\text{--}1{,}083$ on the multi-policy suite, zero pre-deployment simulator rollouts). Partition into $G = 4$ quantile-balanced return strata requiring $m_g \ge 40$ per stratum (pooling deterministically into $G = 3$ only if $m < 160$):
     $$e_i^{(L)} = \frac{\left| \bar{G}_{\text{WM}}^{(L)}(s_{t_i}, a_{t_i:t_i+L-1}, c_i) - \left( G_{t_i:t_i+L}^{\text{obs}} + \gamma^L \bar{V}_{\text{WM}}(s_{t_i+L}, c_i) \right) \right|}{\max\left( u_{\text{raw}}^{(L)}(s_{t_i}, a_{t_i:t_i+L-1}, c_i), \epsilon_{\text{floor}}^{(L)} \right)}, \quad \hat{q}_{1-\alpha, g}^{(L)} = \text{Quantile}_{\lceil (m_g+1)(1-\alpha) \rceil / m_g}\left( \{e_i^{(L)}\}_{i \in I_g} \cup \{\infty\} \right),$$
     where $\epsilon_{\text{floor}}^{(L)}$ is the 5th percentile of $u_{\text{raw}}^{(L)}$ on $\mathcal{D}_{\text{cal}}$, and $\hat{u}_{\text{cal}}^{(L)} = \hat{q}_{1-\alpha, g}^{(L)} \cdot u_{\text{raw}}^{(L)}$.
   - **Scope of guarantee**: Finite-sample false-alarm control at rate $\le \alpha$ within each return stratum $g$ holds on exchangeable offline trajectories. Under `CMA-MAE` search and test-time physics perturbations, exchangeability breaks; there $\hat{u}_{\text{cal}}^{(H)}$ and $\hat{u}_{\text{cal}}^{(w)}$ act as scaled uncertainty triggers (`[C57]`, `SODA-MPC` `[C77]`).

### 2.2 Evolutionary Search: Batched GPU Uncertainty-Penalized `CMA-MAE` (`qd.py`)
- Vectorize $P$-candidate $H$-step rollouts on GPU and pass batched NumPy fitness and descriptor arrays to `pyribs` `[C53]` `CMA-MAE` `[C38]`.
- Score each candidate policy $\theta$ with a lower-confidence-bound objective penalizing $H$-step return uncertainty and descriptor spread (`G-EA-01`):
  $$F_{\text{LCB}}(\theta) = \hat{J}_{\text{WM}}(\theta) - \beta_v \hat{u}_{\text{cal}}^{(H)}(\theta) - \beta_b \left\| \sigma_b(\theta) \right\|_1.$$
- Admit $\theta$ into archive $\mathcal{A}$ only when $\hat{u}_{\text{cal}}^{(H)}(\theta) \le u_{\max}$, setting $u_{\max}$ to the 95th percentile of $\hat{u}_{\text{cal}}^{(H)}$ on $\mathcal{D}_{\text{cal}}$.

### 2.3 Single-Actor Distillation & 3-Tier Dual-Process Control (`policy.py`, `agent.py`)
- Distill archive elites $\{(\theta_c, c)\}_{c \in \mathcal{A}}$ into one **latent** System 1 actor $\pi_\psi(a \mid z, c)$ taking detached encoder states $z_t = \text{sg}(E_\phi(s_t))$ (`DCG-MAP-Elites` `[C43]`, avoiding explicit routing drops `[C49]`).
- At step $t$, compute $w$-step action-conditioned TD residual $r_t$ over executed actions $a_{t-w:t-1}$:
  1. **Fast System 1 ($r_t \le \hat{u}_{\text{cal}}^{(w)}$)**: run $\pi_\psi(a_t \mid z_t, c_t)$ in `< 1 ms` with zero search.
  2. **Zero-Search Niche Switch ($r_t > \hat{u}_{\text{cal}}^{(w)}$ and $\min_{c \in \mathcal{A}} \hat{u}_{\text{cal}}^{(w)}(z_t, c) \le \tau_{\text{OOS}}$)**: pick a backup descriptor via discounted UCB (`G-EA-02`):
     $$c_t = \arg\max_{c \in \mathcal{A}} \left[ \hat{Q}_{\text{WM}}(z_t, c) - \beta_v \hat{u}_{\text{cal}}^{(w)}(z_t, c) + \kappa \sqrt{\frac{\log(t + 1)}{N_t(c) + 1}} \right].$$
  3. **System 2 Residual-Adapted Conformal MPPI (`RA-MPPI`, when $\min_{c \in \mathcal{A}} \hat{u}_{\text{cal}}^{(w)}(z_t, c) > \tau_{\text{OOS}}$)**: fit a ridge-regularized dynamics residual $W_{\text{res}}$ (`< 2 ms`, shrinking to nominal when buffer `< 10`) on the rolling buffer of the last $B = 48$ real transitions, then run $M$-iteration uncertainty-penalized MPPI ($\bar{G}_{\text{adapted}} - \beta_{\text{S2}} \hat{u}_{\text{cal}}^{(w)}$).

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

### 4.2 Validation Suite Results (RTX 5080 — Verdict: `NO_GO`)
Original locked thresholds (`configs/walker2d_validation.json`, unchanged):
- **Go (all 4 required)**:
  1. Offline Mondrian coverage `>= 0.89` across all `G = 4` strata AND uncertainty head hits Spearman `rho >= 0.72` across held-out, random off-support, and shifted-physics (`1.5x` mass, `0.7x` actuator) rollouts.
  2. `u_max` keeps `>= 25%` archive fill over 150 `CMA-MAE` iterations while cutting imagined-vs-real elite return gap by `>= 35%` vs. unpenalized `CMA-MAE`.
  3. At least `3` distinct archive cells beat the nominal top-1 elite by `>= 15%` return under perturbed MuJoCo physics.
  4. `RA-MPPI` beats unadapted OOS MPPI by `>= 15%` return under `2.0x` mass at `<= 25 ms/step`.
- **Observed Day-1 results (`outputs/day1_kill_test/results.json`, `Walker2d-v5`, `K = 8`)**:
  - **Criterion 1B (Ranking — PASS)**: `combined_probe_spearman_rho` (`max`) = **`0.7308`** (`>= 0.72`, beating both `value = 0.7245` and `state_delta = 0.7002`).
  - **Criterion 1A (Calibration)**: Raw 1-sigma coverage (`21.9%`) rose to **`90.7%`** overall (`max`) and **`95.4%`** overall / **`0.941`** min stratum (`state_delta`). On the single 151-episode test split (`n_g = 42` in Stratum 0 at `alpha = 0.10`), `max` min stratum hit `0.857` (`2` episodes shy of `0.89`), keeping the strict overall flag at `NO_GO` without altering `alpha`, splits, or thresholds.
  - **Criterion 2 (Archive Quality — PASS)**: `qd_penalized_fill = 0.540` (`54` elites `>= 25%`), `elite_gap_reduction = 38.4%` (`>= 35%`), `distill_final_val_mse = 0.0078`.
  - **Criterion 3 (Shifted Niches — PASS)**: **`10`** distinct archive cells beat nominal top-1 (`225.9`) by `>= 15%` under `mass_1.5x_act_0.7x`.
  - **Criterion 4 (`RA-MPPI` — PASS)**: Apples-to-apples `K`-head state-space `RA-MPPI` beat unadapted MPPI by **`+18.3%`** (`107.5` vs `90.9`) on `mass_2.0x` at **`13.22 ms/step`** (`<= 25 ms`; `76.4%` 1-step dynamics MSE cut).

### 4.3 Updated Execution Path (`2026-12-21` -> `2027-02-14` -> Submission)
- **Completed (`Dec 20`)**: `uv` Python 3.12 + `torch+cu130` env, full 11-module `src/calibqd/` package, matched baselines, CLI, 7 passing unit/integration tests, and verified `Walker2d-v5` Day-1 bottleneck resolution (Criteria 2, 3, 4, and `probe_rho = 0.7308` passing).
- **Next (Week 2–3)**: Anchor `DualProcessAgent` nominal startup on the `theta = 0` BC archive cell (`bc_base_nominal = 2,836.6`), then run matched baselines (`AlwaysOnMPC`, `DirectTakeover`, `UnadaptedOOSMPPI`, `MultiPolicyRouter`, `DA-QD`) on identical splits via `scripts/run_benchmark.py` across `walker2d`, `hopper`, and `halfcheetah` (add IQL/HER TD stitching only if re-enabling sparse `AntMaze`).
- **Week 4 (`Jan 11–17`)**: Full 5-seed × dense locomotion/manipulation × 4-perturbation sweep (`~18–24 GPU-h` on RTX 5080) + core ablations.
- **Week 5 (`Jan 18–24`)**: Bootstrapped 95% CIs, paired permutation tests, per-stratum tables, and 3-panel hero figure.
- **Week 6 (`Jan 25–31`)**: Release `calibqd v0.1.0` on PyPI and GitHub (`MondrianEnsembleCalibrator` + `UncertaintyCMAMAE` usable without MuJoCo) + pretrained checkpoints + 3-minute mass-change notebook.
- **Week 7 (`Feb 1–7`)**: Draft 9-page RLC/NeurIPS paper + appendix, verify every number against raw logs, post arXiv preprint.
- **Week 8 (`Feb 8–14` -> Mar/May)**: Sensitivity checks (`u_max`, `beta_v`, `halfcheetah`) and submit to **RLC 2027** (~March 2027) or **NeurIPS 2027** (~May 2027).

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
