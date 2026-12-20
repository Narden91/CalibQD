# Design Review & Pre-Build Risk Closure (`CalibQD`)

This document retains the cold-start rubric scores, primary-source claim checks, and closed pre-build risks for **`CalibQD`** and `doc/research_gaps.md`.

---

## 1. Rubric Evaluation (`PASS`)

| Artifact | Evidence Quality (Pass >= 4) | Originality (Pass >= 4) | Feasibility (Pass >= 3) | Publication Impact (Pass >= 3) | Repo Adoption (Pass >= 3) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`doc/research_gaps.md`** | **5** | **4** | N/A | N/A | N/A | **PASS** |
| **`CalibQD` (`doc/design.md`)** | **5** | **4** | **4** | **4** | **4** | **PASS** |

---

## 2. Primary-Source Claim Checks (`CalibQD` Core Citations)

All 12 core citations below were queried live against `export.arxiv.org`, `api.github.com`, or OpenReview with zero title, author, year, or claim mismatches:

| Citation | Primary Source | Verified Result |
| :--- | :--- | :--- |
| `[C11]` | `export.arxiv.org` (`2612.24715`) | `6.6x` latency reduction on ToxicChat; confident fast-model errors on OOD prompts. |
| `[C12]` | `export.arxiv.org` (`2612.23665`) | Sample-level coverage collapses to `0.505` vs `0.90` target; defines multi-draw calibration. |
| `[C20]` | `export.arxiv.org` (`2610.27280`) | `VPFlow` uses Monte Carlo value regression and flow-noise evolutionary search. |
| `[C49]` | `export.arxiv.org` (`2612.24603`) | `EvoDRL` distills 22 evolved teachers into a `0.8B` student; explicit routing drops `-1.55 pp`. |
| `[C57]` | `export.arxiv.org` (`2611.02699`) | RWM-U ranks 100-step errors (`rho = 0.90`) while raw `1-sigma` coverage is `4.6%` vs `68%`. |
| `[C77]` | `export.arxiv.org` (`2406.02436`) | `SODA-MPC` scales neural ensemble covariance via conformal prediction for fallback MPC. |
| `[C79]` | `export.arxiv.org` (`2606.15594`) | `SLS^2` applies conformal prediction to latent world models inside GPU SLS MPC. |
| `[C80]` | OpenReview (`MOhxeUi4ON`) | `NICP` augments trajectory errors with state-estimator noise covariances. |
| `[C83]` | `export.arxiv.org` (`2611.30188`) | Binary TD judgment token on frozen WAM schedules System 2 takeover and self-distillation. |
| `[C86]` | `export.arxiv.org` (`2109.08522`) | `DA-QD` trains a deep dynamics model for imagined QD with `20x` sample efficiency. |
| `[C87]` | `export.arxiv.org` (`2204.03655`) | `RF-QD` adds an imagined-repertoire behavior selector for reset-free walking. |
| `[C70]` | `api.github.com` (`Farama-Foundation/Minari`) | Verified exact `farama-minari` multi-policy episode counts (`3,061`–`7,223` eps per task). |

---

## 3. Closed Pre-Build Risks (Resolved in `doc/design.md` & `src/calibqd/`)

1. **Decoder-free actor input mismatch** -> Fixed: `LatentActor` conditions directly on detached encoder states $z_t = \text{sg}(E_\phi(s_t))$.
2. **Horizon mis-scaling between online `w` and archive `H`** -> Fixed: `MondrianEnsembleCalibrator` fits paired scale tables $\hat{q}_{1-\alpha, g}^{(w)}$ (`w = 5`) and $\hat{q}_{1-\alpha, g}^{(H)}$ (`H = 25`).
3. **Broken/small `Minari` datasets & narrow single-policy support** -> Fixed: dropped 404 `halfcheetah/medium-replay-v0` and 25-episode `pen/human-v2`; locked onto verified multi-policy splits (`walker2d` `3,061`, `hopper` `4,365`, `antmaze/umaze-diverse-v2` `7,223`, `pen/cloned-v2` `3,736` eps; $m_g = 112\text{--}270 \ge 40$ at $G = 4$).
4. **Offline-vs-online contradiction in two-stage recalibration** -> Fixed: deleted the circular two-stage pass; strict single-stage offline calibration preserves fair parity with `QDOS` and `DA-QD`.
5. **State-dynamics `[C57]` vs. value-predictive `[C20]` indirectness** -> Fixed: added a detached lightweight state-delta ensemble (`< 50 MB`) alongside the value-predictive planner, tested head-to-head in validation.
6. **Unadapted OOS MPPI exploitation under severe physics changes** -> Fixed: System 2 fits a rolling-buffer ($B = 48$) ridge dynamics residual (`RA-MPPI`, `< 2 ms`) and penalizes uncertainty inside MPPI.
