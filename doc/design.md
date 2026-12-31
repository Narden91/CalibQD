# CalibQD Technical Design

Reference specification for the locked `calibqd v0.1.0` architecture (`configs/positive_eval_locked.json`, SHA-256 prefix `e4b739ea15`). Full proofs, citations (`57` entries), and synced tables live in `manuscript/main.tex` and `lean/`.

---

## 1. Locked Method Summary

### 1.1 World Model & Leak-Free Conformal Calibration
- **Ensembles (`world_model.py`):** Shared-encoder $K{=}8$ latent world model ($d_z{=}64$, width $256$, $H{=}25$, $w{=}5$, $\gamma{=}0.99$, $\lambda_a{=}0.2$, $\lambda_c{=}0.1$) with train-only normalizers, paired with a detached $K{=}8$ state-delta ensemble (width $128$, zero gradients into $E_\phi$).
- **Horizon-matched spread:** State-anchored value spread for $L \le w$ and latent value-head spread for $L > w$, combined with normalized multi-step state divergence via $L_2$ quadrature (`rms`).
- **Leak-free preprocessing (`conformal.py`, `metrics.py`):** Quadrature medians, spread floors ($q_{0.05}$), Mondrian bin edges ($G{=}4$, fallback $G{=}3$ if $m{<}160$), and signal selection fit strictly on $\mathcal{D}_{\text{val}}^{\text{wm}}$ (`10%` of train). One slice per episode in $\mathcal{D}_{\text{cal}}$ (`15%`) yields Beta-Binomial Mondrian PAC multipliers ($\alpha{=}0.10$, $\delta_{\text{PAC}}{=}0.10$) at $w{=}5$ and Monte Carlo return split-conformal multipliers ($\alpha{=}0.10$) at $H{=}25$. External bin edges fall back symmetrically when any stratum falls below `min_stratum_episodes`.
- **Scope:** Finite-sample PAC bounds hold on i.i.d. offline episodes; under QD search and test-time physics shift, calibrated bounds act as offline-scaled triggers rather than closed-loop safety certificates.

### 1.2 Offline Repertoire Search & Execution
- **Nominal policy ($\pi_{\text{nom}}$):** Raw-state BC (width $256$, top $20\%$ episodes, $200\text{k}$ samples, $60$ epochs, cosine LR, data-fitted obs norm) stored in cell `0`.
- **Decoupled prior ($\pi_{\text{prior}}$):** Raw-state BC (width $256$, $120\text{k}$ samples, $40$ epochs, behavior-stratified return weights $\beta{=}1.5$) used whenever $\pi_{\text{nom}}$ covers $< 40\%$ of training descriptor cells.
- **Batched `CMA-MAE` (`qd.py`):** $10{\times}10$ grid with horizon-matched train-only 2nd--98th percentile descriptor bounds ($+5\%$ padding), `16` initial plus `16` mid-trajectory start states, $200$ iterations, $4$ `LM-MA-ES` emitters (`[-2, 2]`, $\rho_{\text{res}}{=}0.5$), LCB objective $\hat{J}_{\text{WM}} - 2.0\hat{u}_{\text{cal}}^{(H)} - 0.5\|\sigma_b\|_1$, and admission filter $\hat{u}_{\text{cal}}^{(H)} \le u_{\max}^{(H)}$.
- **Explicit elite bank vs. distillation (`policy.py`, `baselines.py`):** The locked config sets `use_explicit_elite_bank = true` (`MatchedMultiPolicyRouterBaseline` with `_EliteBankActor` in `.eval()` mode) to avoid distillation error while running under CUDA Graphs. `LatentActor` distillation remains available as a single-factor ablation.

### 1.3 Online Three-Tier Control (`adapters.py`, `detector.py`, `mppi.py`, `agent.py`)
- **Detection (`detector.py`):** Stride-$w$ policy-invariant `conformal_dyn` CUSUM (`conformal_dyn_p_value`), symmetric alert exit (`symmetric_alert_exit = true`), disabled extreme TD bypass (`disable_extreme_td_bypass = true`), per-stratum dynamics RMSE limits ($1.75\,Q_{0.95}$), and fast-surprise single-step checks ($1.35\,Q_{0.99}$).
- **Adaptation (`adapters.py`):** `CoupledFeatureRidgeAdapter` fits closed-form $32$-dim random-feature ridge residuals on rolling transitions ($B{=}48$, $B_{\min}{=}5$, $\lambda_{\text{ridge}}{=}10$, bias penalty `2.0`, clamp `2.5 sigma`) and exports static MLP buffers for CUDA-Graph replay (alongside `ResidualDynamicsAdapter` and `OnlineSGDDynamicsAdapter` ablations).
- **Tier 2 / Tier 3 routing (`detector.py`, `mppi.py`, `agent.py`):**
  1. Brief Tier-3-first stabilization ($10$ steps) on first alarm from $c_0$.
  2. Adapted backup scoring uses horizon-normalized reward $R_{2w}/(1-\gamma^{2w})$ (dropping stale nominal $V_{\text{nom}}$) with optional eager CPU top-$k$ pruning (`tier2_prune_top_k = 12`).
  3. Leaving $c_0$ uses differential uncertainty dominance (`tier2_differential_margin = true`, $\eta_{\text{sw}}{=}1.5$): $\operatorname{UCB}(c^*) \ge \operatorname{UCB}(c_0) + \delta_{\text{sw}} + \eta_{\text{sw}}\max(0, \hat{u}_{\text{cal}}^{(w)}(s_t, c^*) - \hat{u}_{\text{cal}}^{(w)}(s_t, c_0))$.
  4. Rejected Tier-2 searches defer MPPI by one step (`tier2_defer_mppi_on_reject = true`) with a `2`-window reject cooldown (`tier2_reject_cooldown_windows = 2`) to eliminate same-step tail spikes.
  5. Periodic two-niche adapted nominal probing (`every 3 windows`) requires clean nominal dynamics (`probe_require_nominal_dyn_clean = true`), matching the Lean rollback invariant.
  6. Tier 3 runs stride-2 prior-anchored RA-MPPI ($H_{\text{MPPI}}{=}5$, $64$ samples with exact sample-0 `a_prior`, $2$ iter., $\sigma{=}0.12$, base prior weight $w_0{=}35.0$ decoupled from softmax temperature, drift decay $\alpha_{\text{drift}}{=}4.0$ enabled after `15` buffer steps).

---

## 2. Datasets, Stack, and Evaluation Protocol

- **Stack:** Python `3.12` (`uv`), PyTorch strict-FP32 manual CUDA Graphs (`< 2 GB` VRAM on GPU; pinned multi-thread CPU execution on Linux servers), `ribs`, `minari`, `mujoco`.
- **Benchmarks (`70%` train / `15%` cal / `15%` test):** `Walker2d-v5` (`3,022` eps), `Hopper-v5` (`4,365` eps), `HalfCheetah-v5` (`3,000` eps), `AdroitHandPen-v2` (`3,736` eps; non-saturating log-velocity descriptor and coupled position-servo `actuator_0.7x` scaling), and `Ant-v5` (`4,137` kept / `4,151` raw eps; 4-leg redundant morphology with verified actuator pairs `(0,1)=leg4`, `(2,3)=leg1`, `(4,5)=leg2`, `(6,7)=leg3`). Sparse `AntMaze` is out of scope for dense Monte Carlo value regression.
- **Perturbation suite (`full`):** Combines `STANDARD_PERTURBATIONS`, `MODERATE_PERTURBATIONS` (`mass_0.75x`, `mass_1.25x`, `actuator_0.80x`, `friction_0.70x`), and task-specific actuator/onset faults (`FAULT_PERTURBATIONS_BY_TASK`), with disjoint per-seed episode seeds (`seed * 1000 + 500 + ep_idx`).
- **Pre-registered confirmation (`scripts/linux/run_all.sh`, seeds `16..25`, `10` eps/cond):**
  - Primary outputs: `outputs/benchmarks_heldout/` (including `sp_mppi_closed_loop`, `calibqd_coupled_ridge`, `calibqd_online_sgd`, `mpr_matched`, `td3bc`, `calibqd_td3bc`).
  - Causal and calibration ablations: `outputs/ablations_heldout/` (4-way detector, 3-way adapter, explicit-elite vs distilled, Pillar-1 offline QD calibration ablation, `eta` sweep, `TD3+BC`, and reset-isolated GPU/CPU latency from locked stage checkpoints).
  - Statistical reporting (`manuscript/scripts/sync_results.py`): Task-stratified bootstrap CIs, exact $2^S$ sign-flip permutation p-values ($S \le 12$), equal-weight shifted-`BC` normalization, Stouffer meta-Z, ANOVA variance decomposition, and premature-termination / low-return failure rates.
