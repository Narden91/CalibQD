# CalibQD Top-Conference Submission Plan (ICML 2027 / NeurIPS 2027)

Actionable checklist from the active Linux CPU confirmation run (`seeds 16..25`, 5 tasks) to a camera-ready-quality double-blind submission at **ICML 2027** (primary) or **NeurIPS 2027** (fallback).

---

## 1. Deadlines & Format Targets

| Venue | Key Dates (AoE) | Main Page Limit | Format & Review | Status |
|---|---|---|---|---|
| **ICML 2027** *(primary)* | OpenReview profile: **Dec 31, 2026** (suggested)<br>Abstract: **Jan 14, 2027**<br>Full paper: **Jan 22, 2027** | **8 pages** main body (+ unlimited References, Impact Statement, Appendices) | `icml2027.sty`, two-column, strict double-blind | Official (`icml.cc`) |
| **NeurIPS 2027** *(fallback)* | Projected abstract: **early May 2027**<br>Projected full paper: **early May 2027** | **9 pages** main body (+ Paper Checklist, References, Appendices) | `neurips_2027.sty`, single-column, strict double-blind | Projected (dates not yet released on `neurips.cc`) |

Decision rule: submit to **ICML 2027** only if the Dec 30 results clear the empirical checks in Section 3 (or after a bounded RTX 5080 fix before Jan 14). If a deeper algorithmic fix is needed, pivot to **NeurIPS 2027** instead of submitting an unconvincing draft.

---

## 2. Step-by-Step Timeline

### Phase A: While the Linux CPU Run Executes (Dec 27–29)
1. **Verify OpenReview account (~10 min, before Dec 31):** Confirm active profile, verified institutional email (`uef.fi`), and DBLP/ORCID links on `openreview.net`.
2. **Download official style files (~5 min):** Save `icml2027.sty` and `icml2027.bst` from `icml.cc` into `manuscript_icml/`.
3. **Monitor Linux server once per day (~2 min/day):** Use the server-check agent prompt in Section 5 (or run `bash scripts/linux/launch_status.sh`). Never touch `configs/positive_eval_locked.json` or running checkpoints.
4. **Build the 8-page double-blind ICML draft (`manuscript_icml/main.tex`, ~6–8 h):**
   - Remove author name, affiliation, email, ORCID, CRediT, and local paths.
   - Tighten main body to 8 pages:
     - **Pages 1–2:** Abstract, Introduction (3 sharp claims), compact Related Work.
     - **Pages 2.5–4.5:** Method (locked `conformal_dyn`, `CoupledFeatureRidgeAdapter`, explicit elite bank, paired-horizon calibration, 1 architecture figure, 1 short algorithm box).
     - **Pages 5–7.5:** Results (main 5-task x 10-seed summary table, Pareto return-vs-latency figure, causal ablation table covering Pillar-1 QD calibration + detector + adapter + `TD3+BC`).
     - **Page 8:** Limitations, Conclusion, and mandatory **Impact Statement** (placed after Conclusion; does not count toward the 8-page limit under ICML rules, verify in official `icml2027` instructions).
   - Move Lean 4 theorem tables, full per-condition tables, `S=3` sensitivity sweeps, and single-seed dispersion tables to unlimited Appendices.

### Phase B: Pull Results & Run Go/No-Go Checks (Dec 30)
1. **Pull Linux outputs to local workstation (~5 min):**
   ```bash
   rsync -avh --progress user@server:~/CalibQD/outputs/benchmarks_heldout/ outputs/benchmarks_heldout/
   rsync -avh --progress user@server:~/CalibQD/outputs/ablations_heldout/ outputs/ablations_heldout/
   ```
2. **Fill GPU CUDA Graphs latency rows on local RTX 5080 (~5 min):**
   The Linux server has no GPU, so `outputs/ablations_heldout/latency_profile.json` only holds `cpu_1t` and `cpu_4t`. Run on your local RTX 5080 using the synced `seed_16` checkpoint (write to a separate GPU file first or merge `gpu_cuda_graphs` into `latency_profile.json` so Linux CPU numbers stay untouched):
   ```powershell
   .\.venv\Scripts\python.exe scripts/profile_latency.py `
     --config configs/positive_eval_locked.json `
     --task walker2d --seed 16 --uncertainty-source auto `
     --checkpoint-root outputs/benchmarks_heldout `
     --dataset-cache-dir outputs/dataset_cache `
     --output outputs/ablations_heldout/latency_profile_gpu.json
   ```
   Then copy `backends["gpu_cuda_graphs"]` from `latency_profile_gpu.json` into `outputs/ablations_heldout/latency_profile.json`.
3. **Sync tables, figures, and statistics (~2 min):**
   ```powershell
   .\.venv\Scripts\python.exe manuscript/scripts/sync_results.py `
     --multiseed-dir outputs/benchmarks_heldout `
     --causal-dir outputs/ablations_heldout `
     --strict
   ```
   Confirm exit code `0`, `0` non-finite issues, `0` pending cells, and `5/5` tasks loaded.
4. **Score all 4 empirical go/no-go checks in Section 3 (~20 min).**

### Phase C: Polish, Mock Review, and Submit (Dec 31 – Jan 22)
1. **Dec 31 – Jan 7:** Populate exact `S=10` numbers in `manuscript_icml/main.tex`, check every figure/table width in two-column layout, and run `manuscript-code-polish` (`scan` + `verify-diff`) so zero old wording or stale numbers remain.
2. **Jan 8–11:** Run a hostile mock-ICML review pass on the compiled 8-page PDF + appendix. Fix every overclaim, figure overlap, or missing statistical detail.
3. **Jan 12–13:** Prepare the anonymized code release (`anonymous.4open.science` or OpenReview supplementary `.zip`), excluding `.git/`, `.venv/`, `outputs/`, and personal paths (`emanu`, `uef.fi`, `Progetti_python`). Verify `pytest tests/` (`63/63`), `ruff check` (`0` errors), and `ISOLATION_OK` inside the clean export.
4. **Jan 14 (AoE):** Register title, abstract, and OpenReview metadata on `icml.cc`.
5. **Jan 15–21:** Final proofread, check double-blind PDF metadata (`pdfinfo`), verify exact 8-page main body limit, and upload final PDF + supplementary archive **at least 24 hours before Jan 22 AoE**.

### Phase D: NeurIPS 2027 Pivot (Only If ICML Go/No-Go Checks Fail)
1. Use Jan–Mar 2027 to fix the exact empirical gap shown on Dec 30 on dev seeds (`0..5`), lock a fresh config SHA-256, and re-run held-out confirmation on fresh untouched seeds (`26..35`).
2. Format in `neurips_2027.sty` (9-page main body + mandatory NeurIPS Paper Checklist).
3. Submit in early May 2027 (verify exact official dates on `neurips.cc` once posted).

---

## 3. Checks to Make Before Submitting

### 3.1 Empirical Go/No-Go Checks (Dec 30 — Decide ICML vs. Pivot)
1. **Data completeness & integrity:**
   - `50/50` benchmark seeds complete (`walker2d`, `hopper`, `halfcheetah`, `pen`, `ant` x `seeds 16..25`), all matching locked config SHA-256 prefix `e4b739ea15`.
   - All 8 files exist in `outputs/ablations_heldout/`: `calibration_4tasks_leakfree.json`, `detector_3way.json`, `mpr_distillation.json`, `online_adapter_cmp.json`, `eta_with_refs.json`, `td3bc_plugin.json`, `qd_calibration_ablation.json`, `latency_profile.json`.
   - Zero `NaN`/`Inf` values (`sync_results.py --strict` exits `0`).
2. **Primary benchmark wins (5 tasks, `S=10`, disjoint `ep_seed`s):**
   - **Nominal parity:** `CalibQD` retains `>= 97%` of `bc_base` nominal return (`p_Holm >= 0.05` vs. `bc_base`, nominal alarm rate `< 2%`).
   - **Shifted return vs. `bc_base`:** Positive pooled shifted-`BC`-normalized delta (`p_Holm < 0.05`) with positive gains on moderate shifts and `Ant-v5` single-leg faults, and no `HalfCheetah` collapse.
   - **Pareto win vs. `sp_mppi_closed_loop` (stride 1):** Matches or beats closed-loop `SP-MPPI` on shifted return while running faster on mean and `p95` latency.
   - **Value over `direct_takeover`:** Higher shifted return on `Ant-v5` and `Pen` (or lower `p95`/`p99` latency and Tier-3 planning rate at matched return).
3. **Single-factor causal ablations (every component pays rent):**
   - **Offline calibration (Pillar 1):** `qd_pac_mondrian` beats `qd_unpenalized_raw` on shifted return (`qd_calibration_ablation.json`) AND `calibration_4tasks_leakfree.json` lifts raw `1sigma` coverage to `>= 90%` overall.
   - **Detector:** `calibqd_conformal_dyn` removes the `HalfCheetah`/`Pen` nominal false-alarm spike while matching or beating `calibqd_rmse_only` and `calibqd_combined`.
   - **Adapter:** `calibqd_coupled_ridge` beats `calibqd_diagonal` (especially on `HalfCheetah`) with lower latency than `calibqd_online_sgd`.
   - **Representation & plug-in RL:** `mpr_matched` (explicit elite bank) matches or beats `calibqd_distilled` at comparable latency, and `calibqd_td3bc` improves over standalone `td3bc`.
4. **Hardware latency separation:**
   - GPU (`gpu_cuda_graphs`, local RTX 5080) and CPU (`cpu_1t`, `cpu_4t`, Linux server) reported in separate backend blocks of `tab_latency_profile.tex`, with `CalibQD` `p99 <= Direct Takeover` (tier decoupling working).

### 3.2 Submission & Formatting Checks (Before Upload)
1. **Strict page & style compliance:** Main text ends on or before **page 8** (ICML 2027) or **page 9** (NeurIPS 2027); zero overfull `\hbox` margins (`> 5 pt`); all figures readable at 100% print zoom.
2. **Strict double-blind check:** Grep compiled text and PDF metadata (`pdfinfo main.pdf`) for author name (`Nardone`, `Emanuele`), institution (`UEF`, `Eastern Finland`, `Joensuu`), ORCID, personal username (`emanu`), and non-anonymous URLs (`github.com/...`). Must return `0` matches.
3. **Mandatory venue sections:**
   - **ICML 2027:** Impact Statement included after Conclusion; compute, hyperparameters, and statistical tests documented.
   - **NeurIPS 2027:** Complete NeurIPS Paper Checklist with honest yes/no/NA justifications linked to exact sections.
4. **Citation & math parity:** `57/57` (or updated count) BibTeX keys cited, `0` uncited, `0` undefined `\ref`/`\Cref`, `0` `[PENDING]` markers, every equation in `main.tex` matches `src/calibqd/` (`agent.py`, `mppi.py`, `adapters.py`, `detector.py`, `conformal.py`) and `lean/`.
5. **Reproducible code archive:** Clean anonymous export passes `pytest tests/`, `ruff check`, `ISOLATION_OK`, and `calibqd verify-config --config configs/positive_eval_locked.json`.

---

## 4. Linux Server Status-Check Agent Prompt

Paste this prompt into your Linux server agent whenever you want a live health check, ETA, and error scan without interrupting the running job:

```text
You are on the headless CPU-only Linux server inside the `CalibQD` repository, where a detached confirmation run (`seeds 16..25`, 5 tasks) is in progress.

Hard rules:
- READ-ONLY inspection by default. Do NOT kill, pause, or restart any active `run_benchmark.py`, `run_causal_ablations.py`, `profile_latency.py`, or `tmux` process.
- Only restart with `--resume` if BOTH `tmux has-session -t calibqd` fails AND `pgrep -f "scripts/(run_benchmark|run_causal_ablations|profile_latency)\.py"` returns empty AND outputs are incomplete.
- Never edit code, configs, or checkpoints, and run no Git write commands.

Run these checks in order:

1. Run the built-in status dashboard:
   ```bash
   bash scripts/linux/launch_status.sh
   ```

2. Check CPU load, RAM, disk space, and live worker processes:
   ```bash
   uptime
   free -h
   df -h .
   ps -eo pid,ppid,%cpu,%mem,etime,cmd --sort=-%cpu | grep -E "run_benchmark|run_causal|profile_latency|run_all" | grep -v grep || echo "NO_ACTIVE_PYTHON_WORKERS"
   ```

3. Scan all logs in `logs/run/` for tracebacks, OOM kills, or failures:
   ```bash
   grep -rnE "Traceback|Error:|FAILED|Killed|Out of memory|MemoryError|NaN|FileNotFoundError" logs/run/ | tail -n 40 || echo "NO_ERRORS_FOUND"
   dmesg -T 2>/dev/null | grep -iE "oom|killed process" | tail -n 10 || true
   ```

4. Estimate progress and remaining time from completed seed timestamps:
   ```bash
   python3 -c "
from pathlib import Path
import datetime as dt

bench = Path('outputs/benchmarks_heldout')
tasks = ['walker2d', 'hopper', 'halfcheetah', 'pen', 'ant']
seeds = list(range(16, 26))
times = []
for t in tasks:
    done = []
    for s in seeds:
        p = bench / t / f'seed_{s}.json'
        if p.is_file():
            mt = p.stat().st_mtime
            done.append((s, mt))
            times.append(mt)
    ckpts = sorted((bench / t / 'checkpoints').glob('seed_*')) if (bench / t / 'checkpoints').is_dir() else []
    latest_ckpt = max((f.stat().st_mtime for d in ckpts for f in d.iterdir()), default=None)
    age = f'{(dt.datetime.now().timestamp() - latest_ckpt)/60:.1f}m ago' if latest_ckpt else 'none'
    print(f'{t:12s}: {len(done):2d}/10 seeds done | ckpt dirs={len(ckpts)} | latest ckpt write={age}')
print(f'TOTAL: {len(times)}/50 seeds done')
if len(times) >= 2:
    span_h = (max(times) - min(times)) / 3600.0
    rate = (len(times) - 1) / span_h if span_h > 0 else 0.0
    rem_h = (50 - len(times)) / rate if rate > 0 else -1
    print(f'Throughput: {rate:.2f} seeds/hr | Rough bench ETA: {rem_h:.1f} hr')
"
   ```

5. Check the last 15 lines of `logs/run/master.log` and the newest `logs/run/bench_*.log`:
   ```bash
   tail -n 15 logs/run/master.log 2>/dev/null || true
   for f in logs/run/bench_*.log logs/run/ablation_*.log; do
       [ -f "$f" ] && echo "=== $f ===" && tail -n 5 "$f"
   done
   ```

Report back in 5 short bullets:
1. Run state (`RUNNING` / `COMPLETED` / `CRASHED` / `STALLED`), active PIDs, CPU%, RAM, free disk.
2. Seed counts per task (`X/10`) and total (`Y/50`), plus stage progress (`bench` / `ablations` / `latency` / `sync`).
3. Latest checkpoint write age (flag `STALLED` if > 90 min with 0% CPU).
4. Any errors, tracebacks, or OOM events (exact file and line, or `None`).
5. Rough ETA to finish (and if crashed, exact failure cause plus the safe `--resume` restart command).
```
