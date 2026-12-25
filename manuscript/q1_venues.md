# Q1 Journal Venue Analysis and Manuscript Check (`manuscript/q1_venues.md`)

Evaluates the current CalibQD manuscript (`manuscript/main.pdf`, `21` pages, `6,286` body words) and ranks the best-fitting Q1 journals with concrete fit rationales, template requirements, and desk-reject risk notes.

---

## 1. Manuscript Double-Check Summary

An automated check of `manuscript/` against `outputs/walker2d_validation/results.json`, `outputs/walker2d_validation/benchmark_spot_check.json`, and `manuscript/references.bib` confirmed:

- **Verified strengths ready for Q1 review**:
  - **Numeric integrity**: Every number in the abstract, prose, Tables 2–5, and Figures 2–3 is generated programmatically from verified JSON outputs via `manuscript/scripts/sync_results.py` (`0` discrepancies).
  - **Citation integrity**: All `34` cited keys resolve cleanly in `manuscript/references.bib` (`0` missing keys, `0` BibTeX warnings); every entry was verified against live arXiv or publisher DOI metadata.
  - **Prose and figure quality**: `deslop` found `0` non-technical hits; `section_stats.py` confirmed the abstract is `245` words (`<= 250` cap) with zero citations/float references; Figure 1 (`160 mm`, `609` DPI) passed color, greyscale, and deuteranopia visual QA.
  - **Scientific honesty**: Single-initialization scope, early-fall detection delay (`mass_1.5x`, `actuator_0.7x`), light-mass rollout myopia (`mass_0.5x`), and dense-reward MC return limits are disclosed transparently.
- **Items to close before submission (tracked in `manuscript/todo.md`)**:
  - **Blocking for any Q1 journal**: Replace `[PENDING]` cells in Table 6 with 6–10 seed results across `Walker2d-v5`, `Hopper-v5`, `HalfCheetah-v5`, and `AdroitHandPen-v2`, plus 3-seed controlled ablations for Propositions 1–2 and decoupled priors.
  - **Minor polish**: Cite or remove the 1 uncited BibTeX entry (`hansen2016cmaes`); add explicit `\Cref{prop:stale-v}` and `\Cref{fig:pareto-bars}` calls in `05_results.tex`; fill author affiliation, ORCID, funding, and public repository URL.

---

## 2. Ranked Q1 Journal Recommendations

### Tier 1: Best-Fitting Primary Targets (Simulation-Native, Strongest Acceptance Odds)

#### 1. *Machine Learning* (Springer Nature) — **Top Overall Recommendation**
- **Status & Metrics**: Q1 (SJR ~`1.03` in *Artificial Intelligence* and *Software*; Impact Factor historically `4.0–5.0`; indexed in SCIE / Scopus / Web of Science).
- **Format & Length**: Springer Nature `sn-jnl` (`sn-basic` or `sn-mathphys-ay`), 150–250 word abstract, no rigid short page cap (`20–25` pages is standard archival length).
- **Why CalibQD fits closely**:
  1. **Direct intellectual lineage**: *Machine Learning* published Vladimir Vovk's foundational paper on training-conditional PAC conformal validity (*Machine Learning* 92(2–3), 2013), which Proposition 1 extends directly to paired-horizon world-model calibration.
  2. **Empirical + algorithmic balance**: The journal explicitly welcomes rigorous algorithmic ML papers paired with systematic ablations, negative results, and transparent failure-mode analyses, without requiring physical robot hardware.
  3. **Minimal formatting work**: `manuscript/main.tex` already uses Springer Nature declarations, author-year citations, a `245`-word abstract, and automatic `\IfFileExists{sn-jnl.cls}` drop-in support.
- **What finishes a competitive submission**: Complete Priority 0 (6 seeds × 4 Minari tasks with bootstrapped 95% CIs and paired permutation tests) and Priority 1 ablations (`manuscript/todo.md`).

#### 2. *Transactions on Machine Learning Research* (TMLR) — **Best Fast / Open-Review Option**
- **Status & Metrics**: Q1 (JMLR Inc., OpenReview platform; rolling submissions; permanently open access with zero APC).
- **Format & Length**: `tmlr.sty` (double-blind OpenReview submission, no strict page limit, author-year `natbib`).
- **Why CalibQD fits closely**:
  1. **Evaluation criteria match the paper**: TMLR reviewers judge strictly on *technical correctness* and *whether claims are supported by evidence*, rather than subjective hype. CalibQD's candid reporting of where `Direct Takeover` or always-on MPC wins is a major asset at TMLR.
  2. **Reproducibility Certification fit**: Releasing `calibqd v0.1.0` with blocked-import isolation tests, pinned JSON configs, and programmatic JSON-to-LaTeX table generation positions the paper well for TMLR's Reproducibility Certification.
  3. **Rolling timeline**: No waiting for conference cycles, with structured interactive public rebuttal on OpenReview.
- **Formatting change needed**: Switch preamble to `tmlr.sty`, anonymize author name and repository URL during review, and remove Springer-specific backmatter labels.

#### 3. *IEEE Transactions on Evolutionary Computation* (IEEE TEVC) — **Best Quality-Diversity Community Fit**
- **Status & Metrics**: Q1 across *Computational Theory*, *Software*, and *AI* (flagship IEEE CIS journal for evolutionary algorithms and QD).
- **Format & Length**: `IEEEtran` two-column (`IEEEtran.bst` numeric citations); **10-page standard limit**, **15-page hard maximum** (over-length page fees apply past page 10).
- **Why CalibQD fits closely**:
  1. **Audience fluency**: TEVC editors and reviewers include core MAP-Elites, CMA-MAE, and surrogate-assisted QD researchers who immediately appreciate the decoupled-prior finding (solving ensemble-uncertainty Goodharting in `CMA-MAE`) and the `64.7%` hallucination gap cut.
  2. **Strong software impact**: `UncertaintyCMAMAE` (`pyribs` plug-in without MuJoCo) directly serves TEVC practitioners.
- **Trade-offs**: Requires converting the `21`-page single-column draft into a tight `10–12` page two-column `IEEEtran` layout (moving detailed per-perturbation tables into IEEE supplementary material) and reframing the introduction slightly more toward evolutionary search under imperfect surrogates.

---

### Tier 2: Strong Secondary Q1 Options

#### 4. *Journal of Machine Learning Research* (JMLR)
- **Status & Format**: Q1 flagship open-access ML journal (no APC, `jmlr2e.sty`, no hard page limit).
- **Fit**: Good fit for broad algorithmic + theoretical ML papers and open-source ML software (`calibqd`).
- **Bar to clear**: JMLR expects deeper theoretical analysis and broad multi-domain validation (`10` seeds across all 4 tasks, plus a tighter formal analysis of horizon-normalized adapted regret in Proposition 2). Better considered as an upgrade target if you expand the theoretical section.

#### 5. *Evolutionary Computation* (MIT Press)
- **Status & Format**: Q1 evolutionary computation journal (`8,000–12,000` words, up to `35` pages including references, MIT Press LaTeX template).
- **Fit**: Generous page budget accommodates all tables, ablations, and proofs cleanly without IEEE over-length fees. Narrower readership in conformal prediction and RL than *Machine Learning* or TMLR.

#### 6. *Journal of Artificial Intelligence Research* (JAIR)
- **Status & Format**: Q1 open-access general AI journal (no APC, `jair.sty`, no rigid page limit).
- **Fit**: Natural home for integrated planning, learning, and dual-process (`System 1 / System 2`) control research. Emphasizes clear reproducibility and thorough baselines across multiple tasks.

#### 7. *IEEE Transactions on Neural Networks and Learning Systems* (IEEE TNNLS)
- **Status & Format**: Q1 IEEE CIS journal (`IEEEtran` two-column, `10–12` page regular limit with over-length charges past page 10).
- **Fit**: Strong overlap with neural ensembles, latent world models, and adaptive control; tighter page compression than Springer *Machine Learning* or TMLR.

---

### Venues to Avoid Without Major Scope Additions

| Journal (Q1) | Why to Avoid Right Now | What Would Be Required |
| :--- | :--- | :--- |
| ***Autonomous Robots*** (Springer Nature) | Explicitly prefers physical robot hardware performance or a detailed sim-to-real transfer study; simulation-only MuJoCo papers face high pushback. | Deploy `CalibQD` on a physical quadruped/manipulator under real payload or motor-gain faults. |
| ***IEEE Transactions on Robotics*** (T-RO) | Premier hardware-oriented robotics journal; simulation-only offline RL/QD benchmarks carry high desk-reject risk. | Real robot hardware experiments + real-time embedded latency validation. |
| ***Artificial Intelligence*** (Elsevier AIJ) | Prioritizes broad foundational AI theory over empirical continuous-control architectures. | Substantially deeper general theoretical theorems beyond Propositions 1–2. |

---

## 3. Side-by-Side Decision Matrix

| Venue | Publisher | Q1? | Template | Length Cap | Review Model | Hardware Needed? | Overall Fit |
| :--- | :--- | :---: | :--- | :--- | :--- | :---: | :---: |
| ***Machine Learning*** | Springer Nature | Yes | `sn-jnl` (ready) | ~20–25 pp (flexible) | Journal peer review | No | **Best (#1)** |
| **TMLR** | JMLR / OpenReview | Yes | `tmlr.sty` | Flexible | Double-blind OpenReview | No | **Best (#2)** |
| **IEEE TEVC** | IEEE | Yes | `IEEEtran` (2-col) | 10 pp std / 15 max | Journal peer review | No | **Strong (#3)** |
| **JMLR** | Microtome (OA) | Yes | `jmlr2e.sty` | Flexible | Traditional OA | No | Good (higher theory bar) |
| ***Evolutionary Computation*** | MIT Press | Yes | MIT EC class | 35 pp max | Journal peer review | No | Good (EC-focused) |
| **JAIR** | AI Access (OA) | Yes | `jair.sty` | Flexible | Traditional OA | No | Good (broad AI) |
| **IEEE TNNLS** | IEEE | Yes | `IEEEtran` (2-col) | 10–12 pp | Journal peer review | No | Moderate (tight cap) |
| ***Autonomous Robots*** | Springer Nature | Yes | `sn-jnl` | ~15–20 pp | Journal peer review | Strongly preferred | Low (sim-only risk) |
| **IEEE T-RO** | IEEE | Yes | `IEEEtran` (2-col) | ~14–20 pp | Journal peer review | Strongly preferred | Low (sim-only risk) |

---

## 4. Recommended Submission Strategy

1. **Primary path (*Machine Learning*, Springer Nature)**: Keep the existing `manuscript/` layout (`sn-jnl` drop-in), finish Priority 0 (`6` seeds × `4` tasks) and Priority 1 ablations in `manuscript/todo.md`, sync Table 6 via `sync_results.py`, and submit directly.
2. **Fast open-review alternative (TMLR)**: If you want faster transparent peer review, zero APC open access, and a Reproducibility Certification for `calibqd v0.1.0`, convert `main.tex` to `tmlr.sty` (double-blind) right after completing Priority 0 and Priority 1.
3. **Evolutionary community alternative (IEEE TEVC)**: Choose TEVC if you want the paper cited primarily by the MAP-Elites / CMA-MAE / QD community and are willing to condense the main text into `10` two-column IEEE pages with supplementary tables.
