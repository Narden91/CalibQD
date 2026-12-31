# CalibQD: Top-Conference Limitations and Alternative Venue Analysis

**Date:** December 30, 2026  
**Repository:** `CalibQD` (Phase-5 manuscript on disk: `manuscript/main.pdf`, 33 pp., `sn-jnl`; active `europa` confirmation run: `5 tasks × 10 seeds 16..25`, finishing December 31, 2026 — results `unverified` until pulled)  
**Companion Plans:** `doc/submission_plan_icml_neurips.md`, `career-strategy-2027-2032/playbooks/04_calibqd_submission.md`

---

## 1. Executive Verdict

- **Top AI conferences (`ICML 2027`, `NeurIPS 2027`, `IJCAI 2027`, `CoRL 2027`):** **Do not submit the current Phase-5 results (`seeds 6..11` / `6..15`) as-is.** Trailing plain `BC` on pooled persistent shift is a high-probability reject at CORE A\* ML venues. **ICML 2027 (Abs Jan 14, Full Jan 22)** is viable **only if** tomorrow's `europa` run clears all four Go/No-Go checks in `doc/submission_plan_icml_neurips.md` on the first pull with zero retuning.
- **Best Q1 journal upgrade over Springer *Machine Learning*:** Springer *Machine Learning* sits in Clarivate **JCR Q2** (`IF ~4.9`; Q1 in Scopus/SJR). If you want a true **Web of Science JCR Q1** journal:
  - **If `europa` beats `BC`, `SP-MPPI`, and `TD3+BC`:** **IEEE TNNLS** (**JCR Q1**, `IF ~9.7`, **JUFO 3**, €0 up to 10 double-column pages + supplement) is the strongest journal credential.
  - **If `europa` ties/trails `BC` or is incomplete:** **Neural Networks (Elsevier)** (**JCR Q1**, `IF ~7.2`, €0 subscription track, no 10-page fee) or **IEEE TCYB** (**JCR Q1**, `IF ~11.3`, **JUFO 2**, €0 up to 10 double-column pages + supplement) fit the full 33-page diagnostic paper cleanly.
- **Best non-A\* top conferences if `europa` is mixed:** **GECCO 2027** (CORE A, EML/QD track, Abs Jan 18 / Full Jan 25) is the native home of Quality-Diversity, and **UAI 2027** (CORE A, Full Feb 26) rewards conformal calibration and failure-mode diagnostics over raw MuJoCo return margins.

*(Note: Verify current Clarivate JCR quartiles and Finnish JUFO levels directly in the official Clarivate and JUFO portals before submission.)*

---

## 2. Current Limitations for Top AI Conferences

Reviewers at ICML, NeurIPS, ICLR, IJCAI, and CoRL evaluate two separate dimensions: **empirical dominance** (which tomorrow's `europa` run directly tests) and **structural scope/soundness** (which remains even if `europa` passes every check).

### 2.1 Empirical Gaps Tested by Tomorrow's `europa` Run (`seeds 16..25`)

| # | Limitation on Current Local Disk | Exact Local Evidence | What `europa` Must Show Tomorrow (Dec 31) |
|---|---|---|---|
| **E1** | **Trails standalone `BC` on persistent shift** | Phase-5 `S=6`: `-0.010` ($p_{\text{Holm}} = 0.087$); `S=10` report: `-0.0125` ($p_{\text{Holm}} = 0.0075$). Even `rmse_only` only ties `BC` (`+0.0022`, $p = 0.495$). | Positive pooled shifted-`BC`-normalized delta with $p_{\text{Holm}} < 0.05$, positive gains on moderate shifts and `Ant-v5`, and no `HalfCheetah` collapse. |
| **E2** | **`HalfCheetah-v5` nominal false alarms & diagonal adapter capacity** | `HalfCheetah` accounts for `63.1%` of the Phase-5 `BC` gap (`6.1%` nominal S2 alarms at `S=10`, dropping nominal parity to `79.3%` vs. `98.5%–99.7%` on other tasks). | `conformal_dyn` cuts nominal alarms `< 2%` (`>= 97%` nominal parity); `CoupledFeatureRidgeAdapter` beats diagonal ridge cleanly without breaking GPU CUDA Graphs. |
| **E3** | **Thin margin over `Direct Takeover` (`DT`) + `p99` tail spikes** | Matches `DT` on return ($\Delta = -0.005$ / $-0.006$, $p_{\text{Holm}} \ge 0.26$) while halving Tier-3 rate (`17.3%` vs. `34.5%`), but 4-thread CPU `p99` (`74.3 ms`) is `~2×` `DT` (`36.4 ms`) when Tier 2 and Tier 3 fire on the same step. | Deferred-reject MPPI brings `CalibQD` `p99 <= DT`, and `Ant-v5` / `Pen` show clear return or Tier-3 savings over `DT`. |
| **E4** | **Underpowered single-factor ablations & per-cell tests** | Phase-5 causal ablations used `S=3` seeds (`0..2`, descriptive); `S=6` exact tests have floor $p_{\min} = 0.03125$, giving `0/32` BH-FDR cells (`q < 0.05`). Pillar-1 QD calibration ablation was missing locally. | Full `5 tasks × 10 seeds` (`50` blocks, $p_{\min} = 0.00195$) plus all 8 held-out ablation JSONs, showing `qd_pac_mondrian > qd_unpenalized_raw` and `calibqd_td3bc > td3bc`. |

### 2.2 Structural Limitations That Remain Even If `europa` Passes 100%

These objections will still be raised by top-conference reviewers and must be addressed explicitly in framing, baselines, or limitations:

1. **No closed-loop safety or coverage guarantee under test-time physics shift:**
   - Proposition 1 (`pac_beta_binomial_quantile`) certifies coverage on i.i.d. held-out offline episodes (`94.2%–95.6%`) and bounds $w$-step TD self-consistency ($\gamma^5 \approx 0.951$ on $\bar{V}_{\text{WM}}$), **not** closed-loop trajectory coverage after physical faults.
   - Top-conference theory reviewers will reject any wording that implies formal closed-loop safety certification under shift. Keep the claim strictly scoped to offline calibration of monitoring and QD penalty thresholds.
2. **Missing external offline-RL and adaptive-control baselines:**
   - Current comparisons focus on `BC`, `TD3+BC` (plugin ablation), and internal planners (`Direct Takeover`, `SP-MPPI`, `AO-MPC`, `AO-RA-MPPI`, `MPR`).
   - ICML/NeurIPS RL reviewers routinely request external SOTA baselines: **offline RL** (`IQL`, `CQL`, `ReBRAC`), **context-conditioned adaptation** (`CaDM`, `RMA`), and **recent conformal MPC** (`Conformal SLS`, `PRMPPI`). Without them, claims must be scoped to dual-process switching on top of a given System-1 policy (`BC` or `TD3+BC`), not absolute offline-RL SOTA.
3. **Dense-reward benchmark scope only (no sparse-reward tasks):**
   - Hindsight Monte Carlo return regression excludes sparse-reward benchmarks (`AntMaze`, sparse `Kitchen`/`Adroit`) that require TD value stitching (`IQL`/`CQL`).
4. **Simulation-only evaluation (zero real-robot hardware):**
   - Acceptable at ICML, NeurIPS, UAI, and GECCO, but a major barrier at robotics venues (`CoRL`, `IEEE RA-L`, `IEEE T-RO`).
5. **High system complexity vs. effect size (Occam's razor critique):**
   - `CalibQD` combines six interacting parts: value-predictive latent ensemble, detached state-delta ensemble, paired $(w, H)$ Mondrian conformal calibration, decoupled-prior CMA-MAE, distilled actor, and 3-tier online ridge/MPPI routing.
   - Unless `europa` shows every single component pays measurable rent in single-factor ablations **and** beats `BC` / `DT` cleanly, reviewers will argue a simpler 2-tier `rmse_only` + `Direct Takeover` or `TD3+BC` baseline is preferable.
6. **Hardware-dependent speed story:**
   - On an RTX 5080 GPU with CUDA Graphs, unadapted stride-2 `SP-MPPI` ran `0.50 ms/step` *faster* than `CalibQD` ($p_{\text{Holm}} = 0.0037$). Latency advantages appear against **adaptive** `AO-RA-MPPI` on GPU (`1.3–2.5×`) and on **CPU** budgets (`2.7–3.5×` mean, `33–76×` median). State this upfront rather than claiming unconditional GPU speedup.
7. **Three Lean 4 soundness caveats (must fix before ANY submission):**
   - **Proof-vs-code drift:** `lean/CalibQD/OnlineControl.lean` proves properties for the older diagonal-affine adapter, not the Dec 27 `CoupledFeatureRidgeAdapter`. Update or remove stale theorems so the Lean specification matches the exact deployed code.
   - **Assumption-transfer gap:** `cusum_expected_log_drift_neg` assumes i.i.d. $\mathrm{Unif}(0, 1)$ null $p$-values, which Markov RL rollouts and fixed split-conformal calibration violate. State the exact idealized scope in the paper.
   - **Theorem count inflation:** Do not headline raw counts (`80` theorems) when roughly one-third are short non-negativity lemmas or hardcoded `Walker2d` bounds; foreground only the non-trivial PAC Beta-Binomial and without-replacement exchangeability counterexample theorems.
8. **Calendar and page-budget risk (ICML 2027 vs. 2027 portfolio):**
   - `manuscript_icml/` does not exist yet. Compressing 33 single-column pages into an 8-page double-blind ICML paper, running local RTX 5080 CUDA-Graph latency profiling, fixing `OnlineControl.lean`, and running a mock review leaves **14 days to Abstract (Jan 14)** and **22 days to Full Paper (Jan 22)**, directly overlapping `CISSN` (Jan 5), `TELO R1` (Jan 7), `conformal_ea_tevc` (Jan 10), and `FLORA` (Jan 17).
   - Pivoting to **NeurIPS 2027 (May)** collides directly with your anchor `ConfLoop-Bench` submission (NeurIPS E&D May).

---

## 3. Alternative Venues: JCR Q1 Journals

| Journal | JCR / JUFO Tier | Cost & Page Rules | Fit: Phase-5 AS-IS | Fit: If `europa` Passes | Key Trade-offs |
|---|---|---|---|---|---|
| **Neural Networks** *(Elsevier)* | **JCR Q1** (`IF ~7.2`) | **€0** subscription track; flexible length (no 10-pp overlength fee) | **Best Q1 option** | **Very high** | Accepts 30+ pp world-model/RL/UQ papers with detailed ablations and honest negative/nuanced comparisons vs. `BC`. Reformatting (`elsarticle`) takes ~1–2 days. |
| **IEEE Trans. on Cybernetics (TCYB)** | **JCR Q1** (`IF ~11.3`), **JUFO 2** | **€0** up to **10 double-col pp**; mandatory **\$175/pp** for pp. 11–14 (hard cap 14) | **Strong** | **Very high** | Core scope is adaptive control + evolutionary/QD optimization + neural models + fault tolerance. Requires condensing main body to 10 double-column pages (move tables/Lean proofs to IEEE supplement) to stay at €0. |
| **IEEE TNNLS** | **JCR Q1** (`IF ~9.7`), **JUFO 3** | **€0** up to **10 double-col pp**; mandatory **\$200/pp** for pp. 11–15 (hard cap 15) | **Borderline / risky** | **Top Q1 + JUFO 3 choice** | Highest Finnish JUFO level (**JUFO 3**). Reviewers expect clear return gains over `BC` and `TD3+BC`; also requires strict 10-pp main body + supplement to avoid \$200/pp fees. |
| **Swarm & Evolutionary Computation (SWEVO)** | **JCR Q1** (`IF ~9.6`) | **€0** subscription track; generous length | **High** *(QD framing)* | **High** | Very receptive to offline surrogate-assisted QD (`CMA-MAE`), rigorous statistical testing (`Holm`/`BH`/`LOTO`), and failure analysis. Trade-off: adds another EC journal alongside TEVC/TELO rather than broadening into ML/control. |
| **IEEE TEVC** | **JCR Q1** (`IF ~15.9`) | **€0** up to 10 pp; overlength fees >10 pp (cap 14) | **Skip** | **Skip** | Conflicts operationally with your Jan 10 `conformal_ea_tevc` submission to the same journal. |
| **JMLR** | **JCR Q1** (`IF ~6.8`) | **€0** Diamond OA; unlimited length | **Low** | **Low–Moderate** | Expects deeper original statistical theory or broad benchmark generality; reserve JMLR MLOSS for `confloop v1.0.0` (Oct 2027). |
| **Springer *Machine Learning*** *(current target)* | **JCR Q2** (`IF ~4.9`), Scopus Q1 | **€0** subscription track; already formatted (`sn-jnl`, 33 pp) | **Ready now** | **Ready now** | Lowest formatting effort (0 days), but drops below Clarivate JCR Q1. |
| **TMLR** | High ML prestige; **not JCR Q1** | **€0** Diamond OA; OpenReview; unlimited length | **Very high scientifically** | **Very high** | Reviewing standard ("claims supported by evidence") is ideal for nuanced `BC` comparisons, but lacks Clarivate JCR Q1 indexing and overlaps your Jan 5 `CISSN` TMLR submission. |

---

## 4. Alternative Venues: Top Conferences (2027)

| Conference | Rank | 2027 Deadlines (AoE) | Format & Cost | Feasibility | Strategic Assessment |
|---|---|---|---|---|---|
| **ICML 2027** *(Rio de Janeiro)* | **CORE A\*** | Abs **Jan 14**, Full **Jan 22** | 8 pp + refs; strict no-extension + submission fee | **Low** (Phase-5) / **Moderate** (if `europa` 100% green) | Highest prestige if `europa` beats `BC`, `SP-MPPI`, and `TD3+BC` cleanly on Dec 31. Hard stop on Jan 22; zero rework past Jan 22. |
| **GECCO 2027** *(Kraków, EML / QD Track)* | **CORE A** *(JUFO 1)* | Abs **Jan 18**, Full **Jan 25** | 8 pp + refs (+ supp.); **€0 OA** under UEF FinELib ACM Open (`@uef.fi`) | **High** (even on Phase-5 AS-IS) | Flagship home of MAP-Elites, CMA-MAE, DCG-ME, and `pyribs`. Reviewers value offline QD archive diagnostics and calibrated surrogates directly. |
| **UAI 2027** *(Toronto)* | **CORE A** | OpenReview acct **Jan 25**; Full **Feb 26** | 8 pp + refs | **Moderate–High** | Strong fit if framed around conformal world-model calibration, Mondrian PAC bounds, and failure modes of uncalibrated ensembles (`41%–54%` → `94%–96%`). Gives 6 extra weeks, but overlaps `ConfLoop-Bench` Phase 1. |
| **ECML PKDD 2027** *(Eindhoven)* | **CORE A** | Research: Abs **Mar 5**, Full **Mar 12** *(Journal Track: Jan 31)* | 16 pp LNCS | **High** | Realistic acceptance probability; lower prestige than CORE A\* / IEEE TNNLS, and Journal Track routes to Springer *Machine Learning* (JCR Q2). |
| **RLJ / RLC 2027** *(Nyborg, Denmark / Providence)* | Top RL venue *(no JCR Q1 yet)* | Rolling RLJ; accepted by **May 1** to present at RLC | Unlimited (RLJ format) | **Moderate** (stronger if `europa` green) | Very strong RL community fit and convenient European location (Nyborg), but tight review turnaround before May 1 and not yet JCR Q1. |
| **IJCAI 2027** *(Kyoto)* | **CORE A\*** | Abs **Jan 4**, Full **Jan 11** | 7 pp + refs | **Not feasible** | Only 4–5 days after `europa` finishes; too tight for 7-page rewrite, GPU profiling, and Lean cleanup. |
| **NeurIPS 2027 / CoRL 2027** | **CORE A\* / Top Robotics** | Projected **May 2027** | 9 pp / 8 pp | **Skip** | Directly collides with `ConfLoop-Bench` (NeurIPS E&D May); CoRL also heavily favors real-robot validation over MuJoCo-only experiments. |
| **L4DC 2027** *(Stockholm)* | Top Control+ML | **Closed** (Nov 13, 2026) | — | **Closed** | Closed for 2027 full papers (Late-Breaking Results Apr 5 only). |

---

## 5. Tomorrow's Decision Protocol (Dec 31, 2026 – Jan 2, 2027)

Once the `europa` run finishes tomorrow:

1. **Pull outputs once** (`outputs/benchmarks_heldout/` and `outputs/ablations_heldout/`).
2. **Add local RTX 5080 GPU CUDA-Graph latency** (`scripts/profile_latency.py` on `seed_16`) into `latency_profile.json`.
3. **Run strict validation:**
   ```powershell
   .\.venv\Scripts\python.exe manuscript/scripts/sync_results.py --multiseed-dir outputs/benchmarks_heldout --causal-dir outputs/ablations_heldout --strict
   ```
4. **Apply the binary routing rule by January 2, 2027** (zero new tuning runs if checks fail):
   - **Case A — All 4 Go/No-Go checks PASS** (`50/50` seeds, beats `BC` at $p_{\text{Holm}} < 0.05$, beats `SP-MPPI`, improves over `TD3+BC`, `p99 <= DT`, nominal parity `>= 97%`):
     - Fix `OnlineControl.lean` to match `CoupledFeatureRidgeAdapter` + state exact CUSUM scope.
     - Choose **either** **ICML 2027** (Abs Jan 14 / Full Jan 22, strict Jan 22 stop) **or** **IEEE TNNLS** (JCR Q1, JUFO 3, 10 double-column pages + supplement, submit by Jan 14).
   - **Case B — Any Go/No-Go check FAILS** (still ties/trails `BC`, `HalfCheetah` instability persists, or ablation fails to pay rent):
     - Fix the 3 Lean 4 wording/soundness items in `manuscript/main.tex` without re-running RL sweeps.
     - **Primary Q1 journal upgrade:** submit Phase-5 (or the completed `S=10` diagnostic dataset) to **Neural Networks (Elsevier, JCR Q1, €0)** — or **IEEE TCYB (JCR Q1, JUFO 2, 10 pp + supplement, €0)** — by **January 14, 2027**.
     - **Optional conference alternative (only if a conference paper is preferred over a Q1 journal):** condense to 8 pages for **GECCO 2027 (EML/QD track, Abs Jan 18 / Full Jan 25)** or **UAI 2027 (Full Feb 26)**.
   - **Hard stop:** Zero `CalibQD` code or experiment tuning after **January 22, 2027** so Q1–Q2 stays protected for `ConfLoop-Bench` and `UQ-conformal`.
