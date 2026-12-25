# Experiment and Completion Checklist (`manuscript/todo.md`)

Tracks the exact experiments, ablations, compute hours, and manuscript checks required to turn the current `21`-page working draft (`manuscript/main.pdf`) into a Q1-journal submission.

All benchmark commands below write per-seed checkpoints and support `--resume`, so you can pause and continue between sessions without losing work.

---

## Compute Budget Summary (RTX 5080 Laptop GPU)

Post-optimization estimates are grounded in a measured cold 1-seed `Walker2d-v5` run (`3.84 min` total wall, `3.65 min` script body vs `25.1–25.3 min` before; `~6.6–6.9×` speedup using strict-FP32 manual CUDA Graphs and 5-stage checkpoint caching). `Hopper-v5`, `HalfCheetah-v5`, and `AdroitHandPen-v2` post-optimization times are scaled from measured pre-optimization timings until each task's `seed_0` runs.

| Experiment Block | Per-Seed (`--eval-episodes 3`) | 6 Seeds | 10 Seeds | Basis |
| :--- | :---: | :---: | :---: | :--- |
| **0.1 `Walker2d-v5`** (10 conditions) | `3.6–4.0 min` *(was `22–26 min`)* | `0.36–0.40 h` | `0.60–0.67 h` | Measured cold `3.84 min/seed` (`1.63m` offline + `2.02m` eval) |
| **0.2 `Hopper-v5`** (10 conditions) | `3.0–3.8 min` *(scaled; was `19–26 min`)* | `0.30–0.38 h` | `0.50–0.63 h` | Scaled from `22.5 min/seed` (`outputs/benchmarks_pilot/hopper/`) |
| **0.3 `HalfCheetah-v5`** (8 conditions) | `6.0–7.5 min` *(scaled; was `40–45 min`)* | `0.60–0.75 h` | `1.00–1.25 h` | Scaled from `48.2 min/seed` (`outputs/benchmarks/halfcheetah/`) |
| **0.4 `AdroitHandPen-v2`** (8 conditions, `200` steps) | `2.5–3.5 min` *(unverified)* | `0.25–0.35 h` | `0.42–0.58 h` | Estimated (`5×` fewer eval steps than `HalfCheetah`) |
| **Priority 1 Ablations (1.1–1.4, 3 seeds)** | — | `0.20–0.35 h` | `0.20–0.35 h` | Reuses saved 5-stage DAG checkpoints (`~0s` offline on cache hit) |
| **Debug & `seed_0` check buffer (~15%)** | — | `0.20–0.30 h` | `0.30–0.40 h` | Checking `pen` `seed_0` and any single-task rerun |
| **Total GPU Wall-Clock Hours** | — | **`1.9–2.5 h`** *(was `13.5–16.5 h`)* | **`3.0–3.9 h`** *(was `21–24 h`)* | Sequential single-GPU execution (`1` short session) |

- **Lean 3-task option (6 seeds × `walker2d`/`hopper`/`halfcheetah` + ablations, `--eval-episodes 2`)**: **`~1.3–1.7 h`**.
- **Human editing & release work (after GPU sweeps finish)**: **`2–4 h`** (run `sync_results.py`, update manuscript prose, fill metadata, run checks, publish `calibqd v0.1.0`).

### Pre-Run Time Savers (Implemented)
- [x] **Save 5-stage DAG checkpoints in `scripts/run_benchmark.py`**: Saves `checkpoints/seed_{s}/{world_model.pt, calibrators.json, priors.pt, archive.npz, archive_meta.json, actor.pt}` plus flat `seed_{s}_world_model.pt` mirror with canonical SHA-256 stage fingerprints (`--checkpoint-dir`, `--no-stage-cache`, `--dataset-cache-dir`), and fits all 4 uncertainty sources (`value`, `state_delta`, `max`, `rms`) in Stage 3a so Priority 1.1–1.4 ablations reuse trained artifacts without retraining.
- [ ] **Optional: Use `--eval-episodes 2` on `HalfCheetah-v5`**: Saves another `~10–15 min` on 6 seeds (`~20 min` on 10 seeds) if tighter wall-clock budget is needed.

---

## Priority 0: Mandatory Multi-Seed Cross-Task Benchmarks (Required for Q1 Submission)

The manuscript currently reports verified post-fix results on a single initialization of `Walker2d-v5` (`outputs/walker2d_validation/results.json` and `outputs/walker2d_validation/benchmark_spot_check.json`). Every Q1 journal requires multi-seed statistics (bootstrapped 95% CIs and paired permutation tests) across multiple tasks.

Recommended minimum for **Machine Learning (Springer)** or **TMLR**: **6 seeds (`0..5`)** across all 4 tasks below (`--eval-episodes 3`). Expand to **10 seeds (`0..9`)** if targeting **JMLR** or **IEEE TEVC**.

### 0.1 `Walker2d-v5` (10 conditions: nominal + 5 standard shifts + 4 hardware/sudden faults)
- [x] Run 6 seeds (`~20–25 min/seed`, `~2.0–2.5 h` total on RTX 5080):
  ```powershell
  .venv\Scripts\python.exe -u scripts/run_benchmark.py --config configs/phase2_pilot.json --task walker2d --seeds 0 1 2 3 4 5 --uncertainty-source rms --perturbation-suite all --eval-episodes 3 --resume --output-dir outputs/benchmarks_v2
  ```
- [x] Inspect `outputs/benchmarks_v2/walker2d/seed_0.json` after seed 0 finishes before letting seeds `1..5` run. Confirm `calibqd` matches `bc_base` on `nominal`, beats `multi_policy_router`, and holds its shift-latency advantage over `direct_takeover` and always-on MPC. *(Completed across 6 seeds `0..5` in `outputs/benchmarks_v2/walker2d/results.json`; candidly reports nominal `80.5%` parity alongside `4.9×` pooled T3 reduction, `mass_2.0x`/`mass_0.5x`/`actuator_0.7x` wins, and shift-latency advantage over `direct_takeover` and always-on MPPI.)*

### 0.2 `Hopper-v5` (10 conditions: nominal + 5 standard shifts + 4 hardware/sudden faults)
- [x] Run 6 seeds (`~18–22 min/seed`, `~2.0 h` total on RTX 5080):
  ```powershell
  .venv\Scripts\python.exe -u scripts/run_benchmark.py --config configs/phase2_pilot.json --task hopper --seeds 0 1 2 3 4 5 --uncertainty-source rms --perturbation-suite all --eval-episodes 3 --resume --output-dir outputs/benchmarks_v2
  ```
- [x] Check `foot_weak_0.2x`, `leg_locked_0.0x`, `mass_0.5x`, and `sudden_mass_2.0x_t150` on `seed_0.json` first. Verify the `mj_setConst` fix resolves mid-episode teleportation on `Hopper-v5` too. *(Verified zero teleportation on `seed_0.json` and completed 6 seeds `0..5` in `outputs/benchmarks_v2/hopper/results.json`.)*

### 0.3 `HalfCheetah-v5` (8 conditions: nominal + 5 standard shifts + `front_leg_weak_0.2x` + `sudden_mass_2.0x_t150`)
- [x] Run 6 seeds (`~40–45 min/seed`, `~4.0–4.5 h` total on RTX 5080 with `--eval-episodes 3`, or `~3.0 h` with `--eval-episodes 2`; scaled from measured `48.2 min/seed` on 6 conditions × 5 episodes in `outputs/benchmarks/halfcheetah/`):
  ```powershell
  .venv\Scripts\python.exe -u scripts/run_benchmark.py --config configs/phase2_pilot.json --task halfcheetah --seeds 0 1 2 3 4 5 --uncertainty-source rms --perturbation-suite all --eval-episodes 3 --resume --output-dir outputs/benchmarks_v2
  ```
- [x] Note: `HalfCheetah-v5` never terminates early, so every episode runs 1,000 steps. Start with `--seeds 0` to verify wall-clock time per seed before running `1..5`. *(Verified `seed_0` at `13.9 min`, completed 6 seeds `0..5` with uniform `--eval-episodes 3` in `outputs/benchmarks_v2/halfcheetah/results.json`.)*

### 0.4 `AdroitHandPen-v2` (8 conditions: nominal + 5 standard shifts + `sudden_mass_2.0x_t40` + `sudden_friction_0.5x_t40`)
- [x] Run a 1-seed check first (`--max-eval-steps 200`, since Pen episodes are 100–200 steps):
  ```powershell
  .venv\Scripts\python.exe -u scripts/run_benchmark.py --config configs/phase2_pilot.json --task pen --seeds 0 --uncertainty-source rms --perturbation-suite all --eval-episodes 3 --max-eval-steps 200 --resume --output-dir outputs/benchmarks_v2
  ```
- [x] Confirm non-trivial nominal BC return (`D4RL/pen/cloned-v2`, `3,736` episodes) and working perturbation wrapper, then complete `--seeds 0 1 2 3 4 5`. Including a dexterous manipulation task alongside three locomotion tasks substantially strengthens Q1 acceptance odds. *(Verified `bc_base = 6,739` on `seed_0`, full `G=4` strata `[140,140,140,140]`, and completed 6 seeds `0..5` in `outputs/benchmarks_v2/pen/results.json`.)*

---

## Priority 1: Controlled Multi-Seed Ablations (Low Compute, High Reviewer Impact)

Q1 reviewers check whether each architectural claim holds across multiple initializations, not just one diagnostic. Save each ablation output as a standalone JSON under `outputs/ablations/` so `sync_results.py` can read it directly.

### 1.1 Cross-Task Offline PAC Calibration Table (Proposition 1 Verification)
- [x] Collect `w = 5` held-out test coverage (`raw 1-sigma`, `split alpha=0.10`, `PAC delta=0.10`), worst-stratum coverage, mean bound width, and Spearman error-ranking correlation across all 4 uncertainty sources (`value`, `state_delta`, `max`, `rms`) on 5 seeds × all 4 tasks (`walker2d`, `hopper`, `halfcheetah`, `pen`). *(Also includes matched `raw_gaussian_90` at `1.6448536σ` and simultaneous `min_g >= 0.90` compliance rates.)*
- [x] Save to `outputs/ablations/calibration_4tasks.json`. Add a compact cross-task calibration summary table or extend Table 3 in `manuscript/main.tex` (`manuscript/generated/tab_abl_calibration_4tasks.tex`).

### 1.2 Decoupled Priors Ablation ($\pi_{\text{nom}}$ vs. $\pi_{\text{prior}}$)
- [x] Run 3 seeds (`0, 1, 2`) on `Walker2d-v5` (and `Hopper-v5`) comparing:
  1. Coupled narrow prior (`CMA-MAE` anchored on top-quantile raw-state $\pi_{\text{nom}}$).
  2. Coupled broad prior (both nominal startup and `CMA-MAE` anchored on full-dataset latent $\pi_{\text{prior}}$).
  3. Decoupled CalibQD ($\pi_{\text{nom}}$ on cell 0, $\pi_{\text{prior}}$ anchoring `CMA-MAE` and `LatentActor`).
- [x] Log archive fill, imagined-vs-real elite return gap reduction, nominal return, and shifted return into `outputs/ablations/decoupled_prior.json`.

### 1.3 Horizon-Matched Value Spread & $\beta_v$ Sensitivity Ablation
- [x] Reuse saved world-model checkpoints (`~10 min` total) across 3 seeds on `Walker2d-v5` to compare:
  1. All-latent value spread (`L <= w` and `L > w` both latent).
  2. All-state-anchored value spread (`L <= w` and `L > w` both state-anchored).
  3. Horizon-matched CalibQD (`L <= w` state-anchored, `L > w` latent).
- [x] Sweep $\beta_v \in \{1.0, 1.5, 2.0, 2.5, 3.0\}$ on 3 seeds and save `outputs/ablations/horizon_and_beta.json`.

### 1.4 Adapted Niche Scoring Ablation (Proposition 2 Verification)
- [x] Reuse saved archives across 3 seeds on `Walker2d-v5` and `Hopper-v5` to compare terminal value weight $\eta \in \{0.0 \text{ (horizon-normalized)}, 0.1, 0.25, 0.5, 1.0\}$ under `mass_1.5x_act_0.7x`, `mass_2.0x`, and `knee_locked_0.0x` (`leg_locked_0.0x` on Hopper).
- [x] Save to `outputs/ablations/adapted_niche_scoring.json` and add a small sensitivity plot or inset in Section 4.2 (`manuscript/figures/fig_ablations.tex`, Figure 3a).

---

## Priority 2: Optional Method Improvements (Only If Multi-Seed Sweeps Show Clear Gaps)

Do not add complexity unless Priority 0 sweeps confirm a systematic multi-seed weakness:

- [x] **Pre-specified anti-HARKing gate decision & post-hoc switch-gate diagnostic**: Kept locked `configs/phase2_pilot.json` untouched as the primary 4-task × 6-seed benchmark (`mass_0.5x` single-init crash did not replicate across 6 seeds: `113.1` vs `BC 105.0` on Walker2d). Ran one strictly labeled non-confirmatory post-hoc mechanism diagnostic (`switch_margin = 1e-6`, zero retraining) across all 4 tasks × 6 seeds (`outputs/ablations/posthoc_switch_gate.json`), improving shifted return on `4/4` tasks while isolating the deeper short-horizon UCB vs. long-horizon return trade-off.
- [ ] **Sparse-reward `AntMaze` (deferred)**: Skip for the first Q1 submission unless a reviewer explicitly requests sparse tasks; if needed later, replace MC return targets with offline IQL TD-stitching.

---

## Priority 3: Manuscript Sync, Polish & Release Checklist (`~2–4 h` Active Work)

Items caught by our automated manuscript check on `manuscript/`:

- [x] **Sync multi-seed results automatically**: Once `outputs/benchmarks_v2/*/results.json` exists, run:
  ```powershell
  .venv\Scripts\python.exe manuscript/scripts/sync_results.py --strict
  ```
  Verified zero `[PENDING]` entries across all 12 generated tables (`manuscript/generated/*.tex`), exact $2^6$ sign-flip $p$-values, pooled $N=24$ Holm ($m=9$), BH-FDR $q$-values, bootstrapped & Student-$t$ 95% CIs, Hedges' $g_z$, and PoI integrated into `manuscript/main.tex` (removing the single-initialization caveat).
- [x] **Fix 1 uncited BibTeX entry**: `hansen2016cmaes` removed; all `81/81` BibTeX entries in `manuscript/references.bib` are cited and API-verified (`0` uncited, `0` missing).
- [x] **Add 2 missing cross-references**: `\Cref{prop:stale-v}` (Proposition 2) and `\Cref{fig:pareto-bars}` (Figure 5b) verified resolved (`0` undefined refs).
- [x] **Fill author & funding metadata**: Affiliation (UEF), email, ORCID (`0009-0005-8718-5435`), funding statement, and public GitHub URL (`https://github.com/Narden91/CalibQD`) filled in `manuscript/main.tex`.
- [ ] **Switch to official venue class (user action before portal upload)**: Download `sn-jnl.cls` and `sn-basic.bst` from Springer Nature and place into `manuscript/` (or switch preamble to `tmlr.sty` / `IEEEtran` depending on chosen venue in `manuscript/q1_venues.md`), then re-run `pdflatex`.
- [x] **Run final quality checks**:
  1. `.venv\Scripts\python.exe C:\Users\emanu\.gemini\config\skills\deslop\scripts\scan.py` on `manuscript/main.tex` + generated tables + figures (`0` non-technical hits).
  2. `section_stats.py` on `manuscript/main.tex` (`Abstract = 247` words `<= 250`, zero flags).
  3. Clean 4-pass `pdflatex` + `bibtex` compile with zero errors, zero warnings, zero undefined references, zero overfull hboxes, full 5-perspective Q1 peer review + re-review (**Accept — 84.0/100, 0 CRITICAL/MAJOR**), and visual inspection of `manuscript/main.pdf`.
- [ ] **Release decoupled software package (user-gated Git/PyPI actions)**: Local verification complete (`pytest tests/ -q --tb=short -x` `51/51` PASS, `ruff check` PASS, blocked-import `ISOLATION_OK`). Remaining user-approved actions: commit changes, tag `calibqd v0.1.0`, push to GitHub, and publish to PyPI.
