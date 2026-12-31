# CalibQD NeurIPS 2027 Design Specification

Locked architecture, theoretical scope, baseline matrix, and two-stage `Europa` CPU execution plan for **NeurIPS 2027** (projected early May 2027; 9-page double-blind main body + Paper Checklist + unlimited Appendix).

---

## 1. Scientific Diagnosis of the Dec 31 Held-Out Run

The 5-task x 10-seed (`16..25`, `N=50` blocks, SHA-256 `e4b739ea15`) confirmation run proved two sharp facts:

1. **Verified strengths:** Leak-free paired-horizon conformal calibration lifts raw $1\sigma$ coverage (`41.7%`--`57.5%` on 4 tasks; `90.0%` on `Ant`) to `94.2%`--`95.7%` overall at $w{=}5$ (`40/50` simultaneous $\ge 90\%$ worst-stratum passes) and `89.5%`--`90.6%` at $H{=}25$ MC; `conformal_dyn` cuts nominal false alarms to `0.0%`--`0.7%` across all 5 tasks.
2. **Root failure modes on pure physics shifts:**
   - Zero-simulator offline `CMA-MAE` on nominal trajectories yields rare shift switches (`Sw% = 0.0%`--`0.6%`), so `CalibQD` loses to its own Tier-1 `bc_base` policy on all 5 tasks (`-0.0140`, $p_{\text{Holm}}{=}0.00060$).
   - `CoupledFeatureRidgeAdapter` degrades `HalfCheetah` (`915.0` unadapted vs. `655.9` adapted) and loses or ties `diagonal_affine` on 4/5 tasks.
   - `tier2_defer_mppi_on_reject` starves Tier-3 activation on `Ant` (`0.2%` S2 vs. `18.4%` for `Direct Takeover`, which gains `+73%` over `BC` on `leg1_locked_0.0x`).
   - `fit_calibrators` hardcoded `use_pac = (horizon == w)`, making `qd_pac_mondrian` identical to `qd_split_conformal` at $H{=}25$.
   - Untuned 15k-step `TD3+BC` collapsed on `HalfCheetah`, `Pen`, and `Ant` (`7%`--`36%` of `BC`).

---

## 2. Locked NeurIPS 2027 Method (Path A + Minimal Pruning)

**Setting:** Strictly zero simulator steps during offline training and QD evolution (`0` env interactions).

### 2.1 Three-Tier Non-Redundant Control
1. **Tier 1 (`~0.25 ms`):** Tuned **Implicit Q-Learning (`IQL`)** (`BaseBCPolicy` interface, expectile $\tau{=}0.7$ twin-Q/V critic with zero OOD Bellman queries, BC-regularized target-Q actor `actor_mode="ddpg_bc"` with `q_alpha=0.5` plus `"awr"` option, train-only observation and reward-scale normalization, constant critic LR with cosine actor LR) validated against `BC` across all 5 tasks.
2. **Tier 2 (`< 2 ms`, zero trajectory search):** Distilled `LatentActor` over an offline `CMA-MAE` archive (`LatentActor` beat explicit elite bank `5/5` on Europa at equal CPU speed), indexed by constraint-aligned physical descriptors:
   - `Walker2d-v5`, `Hopper-v5`, `HalfCheetah-v5`: `[normalized forward velocity, normalized RMS torque effort]`.
   - `AdroitHandPen-v2`: `[non-saturating log pen speed, normalized RMS action effort]`.
   - `Ant-v5`: `[front/back torque share, left/right torque share]`.
   At deployment, Tier 2 filters elites by **conformal descriptor feasibility** ($\hat{d}_{\text{WM}}(\pi_c) + \hat{u}_{\text{desc,cal}}^{(H)} \le c_{\max}$) and selects maximum calibrated UCB.
3. **Tier 3 (fallback constrained/shift RA-MPPI):** Runs immediately when zero archive cells are conformal-feasible or `conformal_dyn` triggers dynamics shift. Uses a **validation-checked diagonal-affine residual adapter** that applies its dynamics correction only when rolling 1-step OOS prediction MSE strictly improves on the nominal state-delta anchor MSE.

### 2.2 Components Removed from Default Path
- Drop `CoupledFeatureRidgeAdapter` and `OnlineSGDDynamicsAdapter` from default runs (keep diagonal-affine + MSE check).
- Drop `use_explicit_elite_bank` default (`LatentActor` is canonical).
- Drop `tier2_defer_mppi_on_reject` starvation.
- Fix `fit_calibrators` so $H{=}25$ supports PAC vs. split-conformal ablation cleanly.

---

## 3. Theoretical Guarantees & Lean 4 Alignment

1. **Theorem 1 (Finite-Sample Mondrian PAC Value & Descriptor Bounds on $\mathcal{D}_{\text{cal}}$):** Distribution-free Beta-Binomial coverage for both value prediction error and per-dimension behavior descriptor prediction error $\hat{u}_{\text{desc,cal}}^{(H)}$ on exchangeable offline episodes (`lean/CalibQD/ConformalPAC.lean`).
2. **Theorem 2 (Shift-Aware Constraint Feasibility Bound):** Union-bound feasibility across $M$ candidate archive cells with explicit total-variation policy-shift caveat $\mathrm{TV}(P_{\pi_c}, P_{\text{cal}})$ for evolved elites (no false closed-loop i.i.d. claims); verified empirically by real-simulator constraint violation rates across all 5 tasks.
3. **Theorem 3 (Online Safety & Rollback Invariants):** 1:1 alignment between `lean/CalibQD/OnlineControl.lean`, `HorizonNormalization.lean`, and production `src/calibqd/` code.

---

## 4. Dual Evaluation Suite & Baseline Matrix

**Tasks (5 cached Minari benchmarks, zero download risk):** `Walker2d-v5`, `Hopper-v5`, `HalfCheetah-v5`, `AdroitHandPen-v2`, `Ant-v5`.

- **Suite A — Test-Time Behavioral & Action-Budget Constraints (persistent + sudden onset):**
  - Locomotion: forward speed cap (state-coupled), RMS torque cap, joint speed + torque cap.
  - `AdroitHandPen-v2`: pen speed cap (gentle manipulation) and action effort cap.
  - `Ant-v5`: front-leg and left-leg torque-share caps (simulating actuator power limits).
  - Metrics: constrained return, violation rate (%), feasibility-weighted return, `Sw%`, `S2%`, latency (ms/step).
- **Suite B — Unmodeled Physics & Actuator Faults (persistent + sudden onset):** Existing recoverable and severe physics/limb faults across all 5 tasks.

**Main Table Baselines (CPU-fast on `Europa`):**
1. `BC` (top-20% raw-state nominal baseline)
2. Tuned `IQL` (also canonical Tier-1 backbone)
3. `Action-Projected IQL` (hard runtime action clipping; anti-triviality check)
4. `Behavior-Conditioned IQL (RvS)` (offline descriptor-conditioned actor; anti-QD check)
5. `MOBILE` / `MOPO` (offline uncertainty-penalized MBRL on the shared world model)
6. `Constrained Closed-Loop SP-MPPI` (`stride=1`, constraint + spread penalty)
7. `2-Tier Direct Takeover` (Tier 1 + Tier 3, no QD archive)
8. `Uncalibrated Offline QD` (`DCG-ME`-style unpenalized `CMA-MAE`, isolates Pillar 1)
*(Focused ablations: `CaDM`, `TD3+BC`, detector modes, adapter check, and $H{=}25$ PAC vs. split vs. unpenalized QD.)*

---

## 5. Two-Stage `Europa` CPU Validation Plan

1. **Stage 1 — Dev Validation (`seeds 0..2`, `Walker2d`, `HalfCheetah`, `Ant`; ~6--8 h `Europa`):**
   - Check 1: Tuned `IQL` matches or beats `BC` on nominal and shifts across all 5 tasks (zero collapse).
   - Check 2: `CalibQD + IQL` beats `IQL`, `Action-Projected IQL`, `RvS`, `Uncalibrated QD`, `Direct Takeover`, and `Constrained SP-MPPI` on Suite A (higher constrained return / lower violation at `< 3 ms/step`, `Sw% >> 0%`).
   - Check 3: Validation-checked adaptation and fixed Tier-3 triggers eliminate Suite B deficits (`CalibQD >= IQL`).
   - Check 4: `qd_pac_mondrian` beats `qd_unpenalized_raw` on real-env feasibility and return.
2. **Stage 2 — Locked Held-Out Confirmation (`seeds 26..35`, all 5 tasks; ~3--4 days `Europa`):**
   - Lock config SHA-256 only after all 4 Stage-1 checks pass.
   - Run fresh untouched `seeds 26..35` across all 5 tasks (`10` episodes/condition, disjoint `ep_seed = seed * 1000 + 500 + ep_idx`).
   - Sync into the 9-page double-blind NeurIPS 2027 manuscript + Paper Checklist (`early May 2027`).
