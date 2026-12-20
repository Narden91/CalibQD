# Prior Work and Differentiation (`CalibQD`)

This document records the 2024–2026 primary-source and GitHub duplication check for **`CalibQD`**. All citations map to `doc/research_gaps.md` (`[C11]`–`[C55]`) and `doc/design.md` (`[C57]`–`[C104]`).

---

## Summary Verdict

| Proposal | Score | Verdict | Closest Prior Paper | Closest Prior Repo | 6-Month Scoop Risk |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **`CalibQD`** (`calibqd`) | **7/10** | **`PROCEED`** | `RF-QD` (`[C87]`, 2022) / `SODA-MPC` (`[C77]`, 2024) | `nicklashansen/tdmpc2` (`[C55]`) | **Low–Moderate** (bridges 3 distinct sub-communities; `0` GitHub name collisions) |

---

## Core Claims Verified Against 2024–2026 Literature

1. **Paired Mondrian Conformal World-Model Scaling (`[C20]`, `[C57]`, `[C12]`)**: Fixes raw ensemble scale collapse (`4.6%` vs `68%`) via $O(N)$ trajectory-clustered Mondrian scale tables $\hat{q}_{1-\alpha, g}^{(w)}$ and $\hat{q}_{1-\alpha, g}^{(H)}$ instead of $O(N^3)$ GPs (`BOP-Elites` `[C40]`), paired with a detached $K = 8$ state-delta anchor tested head-to-head against value spread.
2. **Hindsight-Conditioned Uncertainty-Filtered `CMA-MAE` (`[C38]`)**: Penalizes both $H$-step calibrated return uncertainty and descriptor spread inside GPU-batched `CMA-MAE`, rejecting candidates above the 95th-percentile logged spread $u_{\max}$.
3. **Latent Single-Actor Distillation & 3-Tier Control (`[C43]`, `[C49]`, `[C19]`)**: Distills the archive into one detached-latent actor $\pi_\psi(a \mid z, c)$ (`< 1 ms`), switches niches via zero-search discounted UCB on mild drift, and calls rolling-buffer ridge Residual-Adapted Conformal MPPI (`RA-MPPI`) only on archive-wide support failure.

---

## Closest Prior Work

| Paper / Repo | Year | Venue / Host | Overlap | Key Difference in `CalibQD` |
| :--- | :--- | :--- | :--- | :--- |
| `RF-QD` `[C87]` / `DA-QD` `[C86]` | 2022 / 2021 | arXiv / ICRA | Trains dynamics world models for imagined QD (`DA-QD`) and selects skills online (`RF-QD`). | State-reconstruction dynamics only; no value-predictive loss, Mondrian conformal penalties, single latent actor, or `RA-MPPI` fallback. |
| `SODA-MPC` `[C77]` | 2024 | arXiv | Scales neural ensemble covariance via conformal prediction to trigger safe fallback MPC. | Always-on MPC every step; no QD skill repertoire or `< 1 ms` niche switching. |
| `SLS^2` `[C79]` / `[C78]` | 2026 | arXiv | Conformal latent world-model errors inside constraint-tightened SLS MPC. | Always-on optimization MPC with no QD repertoire or fast System 1 policy. |
| `Calibrating WAMs` `[C83]` | 2026 | arXiv | Binary TD judgment token on frozen WAM triggering System 2 takeover. | Single policy only; no QD backup archive or zero-search niche switch. |
| `AdaReP` `[C82]` | 2026 | arXiv | Modulates MPC replanning cadence online from rollout error. | Training-free MPC caching without QD archives, conformal bounds, or System 1 distillation. |
| `NICP` `[C80]` & `[C81]` | 2026 | OpenReview / arXiv | Conformal intervals for multi-step trajectory / latent world models. | Uncertainty intervals only; does not filter QD archives or drive fast-slow switching. |
| `VPFlow` `[C20]` & `Valdi` `[C84]` / `[C104]` | 2026 | arXiv / GitHub | Value-predictive or value-diffusion world models for single-policy planning. | Single-policy search with no conformal penalties, QD diversity, or niche switching. |
| `tdmpc2` `[C55]` & `pyribs` `[C53]` | 2023–2026 | GitHub | Reference latent MPC (`tdmpc2`) and Python QD library (`pyribs`). | Neither pairs Mondrian conformal world-model uncertainty with distilled dual-process control; `calibqd` has `0` GitHub collisions. |

---

## Search Queries Executed
- Web & arXiv API: `all:"conformal" AND all:"MAP-Elites"`, `all:"conformal" AND all:"quality-diversity"`, `all:"World Model" AND all:"Conformal" AND all:"MPC"`, `"DA-QD"`, `"AdaReP"`, `"SODA-MPC"`, `"Noise-Informed Conformal Prediction"`, `"Valdi"`.
- GitHub API: `calibqd` (`0` repos), `SODA-MPC` (`0` repos), `quality diversity world model`, `Kit115/ValueDiffusionWorldModels`.
