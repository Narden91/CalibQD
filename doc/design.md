# CalibQD Technical Design

Reference specification for the locked `calibqd v0.1.0` architecture (`configs/positive_eval_locked.json`, SHA-256 prefix `ea68823dff`). Full proofs, citations (`57` entries), and per-condition tables live in `manuscript/main.tex` and `lean/`.

---

## 1. Locked Method Summary

### 1.1 World Model & Leak-Free Conformal Calibration
- **Ensembles (`world_model.py`):** Shared-encoder $K{=}8$ latent world model ($d_z{=}64$, width $256$, $H{=}25$, $w{=}5$, $\gamma{=}0.99$, $\lambda_a{=}0.2$, $\lambda_c{=}0.1$) with train-only normalizers, paired with a detached $K{=}8$ state-delta ensemble (width $128$, zero gradients into $E_\phi$).
- **Horizon-matched spread:** State-anchored value spread for $L \le w$ and latent value-head spread for $L > w$, combined with normalized multi-step state divergence via $L_2$ quadrature (`rms`).
- **Leak-free preprocessing (`conformal.py`, `metrics.py`):** Quadrature medians, spread floors ($q_{0.05}$), Mondrian bin edges ($G{=}4$, fallback $G{=}3$ if $m{<}160$), and signal selection (`--uncertainty-source auto`) fit strictly on $\mathcal{D}_{\text{val}}^{\text{wm}}$ (`10%` of train). One slice per episode in $\mathcal{D}_{\text{cal}}$ (`15%`) yields Beta-Binomial Mondrian PAC multipliers ($\alpha{=}0.10$, $\delta_{\text{PAC}}{=}0.10$) at $w{=}5$ and Monte Carlo return split-conformal multipliers ($\alpha{=}0.10$) at $H{=}25$.
- **Scope:** Finite-sample PAC bounds hold on i.i.d. offline episodes; under QD search and test-time physics shift, calibrated bounds serve as offline-scaled triggers rather than closed-loop safety certificates.

### 1.2 Offline Repertoire Search & Distillation
- **Nominal policy ($\pi_{\text{nom}}$):** Raw-state BC (width $256$, top $20\%$ episodes, $200\text{k}$ samples, $60$ epochs, cosine LR, data-fitted obs norm) stored in cell `0`.
- **Decoupled prior ($\pi_{\text{prior}}$):** Raw-state BC (width $256$, $120\text{k}$ samples, $40$ epochs, behavior-stratified return weights $\beta{=}1.5$) used whenever $\pi_{\text{nom}}$ covers $< 40\%$ of training descriptor cells.
- **Batched `CMA-MAE` (`qd.py`):** $10{\times}10$ grid with train-only 2nd--98th percentile descriptor bounds ($+5\%$ padding), $16$ initial start states, $200$ iterations, $4$ `LM-MA-ES` emitters (`[-2, 2]`, $\rho_{\text{res}}{=}0.5$), LCB objective $\hat{J}_{\text{WM}} - 2.0\hat{u}_{\text{cal}}^{(H)} - 0.5\|\sigma_b\|_1$, and admission filter $\hat{u}_{\text{cal}}^{(H)} \le u_{\max}^{(H)}$.
- **Single-actor distillation (`policy.py`):** Distills elites into one residual `LatentActor` ($40$ epochs) anchored on $\pi_{\text{prior}}$.

### 1.3 Online Three-Tier Control (`agent.py`)
- **Detection (`ShiftDetector`):** Stride-$w$ conformal TD checks, unconditional Bonferroni CUSUM ($p_t = \min(1, 2\min(p_{\text{TD}}, p_{\text{dyn}}))$ for $t > 2w$), per-stratum dynamics RMSE limits ($1.75\,Q_{0.95}$), and fast-surprise single-step checks ($1.35\,Q_{0.99}$).
- **Adaptation (`ResidualDynamicsAdapter`):** Box-constrained diagonal-affine ridge fit $\Delta\hat{s}_{\text{adapt}} = \mathbf{g}\odot\Delta\hat{s}_{\text{nom}} + \mathbf{b}$ with $g_j \in [0.2, 1.5]$, $\lambda_{\text{ridge}}{=}10$, rolling buffer $B{=}48$ ($B_{\min}{=}5$).
- **Tier 2 / Tier 3 routing (`Tier2Selector`, `DualProcessAgent`):**
  1. Brief Tier-3-first stabilization ($10$ steps) on first alarm from $c_0$.
  2. Adapted backup scoring uses horizon-normalized reward $R_{2w}/(1-\gamma^{2w})$ (dropping stale nominal $V_{\text{nom}}$).
  3. Leaving $c_0$ requires uncertainty-scaled dominance $\operatorname{UCB}(c^*) \ge \operatorname{UCB}(c_0) + \delta_{\text{sw}} + \eta_{\text{sw}}\hat{u}_{\text{cal}}^{(w)}(s_t, c^*)$ ($\delta_{\text{sw}}{=}0.0$, $\eta_{\text{sw}}{=}2.0$).
  4. Periodic two-niche adapted nominal probe every $2$ windows rolls back to $c_0$ whenever $c_0$ is in support and beats the active backup.
  5. Tier 3 runs stride-2 drift-adaptive RA-MPPI ($H_{\text{MPPI}}{=}5$, $64$ samples, $2$ iter., $\sigma{=}0.12$, base prior weight $w_0{=}35.0$, drift decay $\alpha_{\text{drift}}{=}4.0$).

---

## 2. Datasets, Stack, and Held-Out Results (`seeds 6..11`)

- **Stack:** Python `3.12` (`uv`), `torch+cu130` (RTX 5080, strict-FP32 manual CUDA Graphs, `< 2 GB` VRAM), `ribs`, `minari`, `mujoco`.
- **Benchmarks (80% train / 15% cal / 5% test):** `Walker2d-v5` (`3,022` eps), `Hopper-v5` (`4,365` eps), `HalfCheetah-v5` (`3,000` eps), and `AdroitHandPen-v2` (`3,736` eps; position-servo `actuator_0.7x` scales `gainprm[:,0]` and `biasprm[:,1]` together). Sparse `AntMaze` is out of scope for dense Monte Carlo value regression.
- **Held-out confirmation (`outputs/benchmarks_v3_heldout/`, `6` seeds × `10` eps/cond, warmed `act+obs` timing, stride-matched baselines):**
  - **Calibration (`outputs/m3_ablations_heldout/`):** Raw $1\sigma$ collapses (`40.5%–59.2%`); leak-free PAC reaches `93.7%–96.1%` overall (`15/24` simultaneous $\ge 90\%$ worst-stratum runs; `6/6` `Walker2d-v5`); `--uncertainty-source auto` selects `value` on `6/6` `Pen` seeds ($\rho{=}0.693$); $H{=}25$ MC split conformal averages `89.7%`.
  - **Nominal parity & archive fill:** `Walker2d` `99.4%` (`66.8` elites), `Hopper` `98.7%` (`70.8` elites), `HalfCheetah` `96.7%` (`67.5` elites), `Pen` `99.5%` (`18.3` elites); pooled nominal matches `BC` ($p_{\text{Holm}}{=}0.910$) and beats `SP-MPPI` ($+0.619$, $p_{\text{Holm}}<0.0001$).
  - **Shifted return & latency:** Beats stride-matched `SP-MPPI` on persistent shift ($+0.041$, $p_{\text{Holm}}{=}0.0001$, LOTO-stable `4/4` tasks) and runs `2.7–3.5×` faster mean (`33–76×` median) on CPU (`outputs/m3_ablations/latency_profile.json`). Matches `Direct Takeover` on persistent shift ($-0.005$, $p_{\text{Holm}}{=}0.428$) at `2.0×` lower Tier 3 usage (`17.3%` vs `34.5%`), beats adaptive `AO-RA` `1.3–2.5×` on GPU, and ranks #1 on `10/32` shifted cells. Trails standalone `BC` slightly on persistent shift ($-0.010$, $p_{\text{Holm}}{=}0.087$; `63.1%` from `HalfCheetah-v5`).
- **Single-factor causal ablations (`outputs/m3_ablations/`):** Distillation matches `MPR-matched` within `1%–3%` at `1.6–2.7×` lower latency; `OnlineSGDDynamicsAdapter` doubles `HalfCheetah` persistent return (`296.2 -> 592.6`) at `8.4×` GPU $p_{95}$ tail cost; `rmse_only` detection cuts nominal alarms `12×` (`8.5% -> 0.7%`) and lifts locomotion return; `TD3+BC` integrates cleanly as System 1; 6-seed horizon-matched spread beats all-latent on both `Walker2d-v5` and `Hopper-v5`.
- **Verification:** `61/61` pytest pass, `ruff check` `0` issues, `ISOLATION_OK`, `80` Lean 4 public theorems (`69` audited, zero warnings), `sync_results.py --strict` exit `0`, clean `calibqd-0.1.0` wheel build and isolated import.
