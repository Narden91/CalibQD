# After Europa Finishes — Checklist, Commands & Agent Prompts

Use this checklist once Europa sends the Telegram completion ping for `calibqd-ablations-sync` (`launch_ablations.sh --parallel --threads 1 --seed-workers 5` + `sync_and_report.sh`).

---

## 1. Saved Local GPU Profile (Already Complete)

- Primary copy: `outputs/ablations_heldout/latency_profile_gpu.json`
- Protected backup (outside `rsync` target): `outputs/export/latency_profile_gpu_rtx5080_seed16.json`
- Profiled on: `NVIDIA GeForce RTX 5080 Laptop GPU`, `walker2d`, `seed=16`, `72` niches, `knee_locked_0.0x`, `warmup=120`, `steps=300` (`shift_triggered=true` on all 7 shifted controllers).

| Controller (`gpu_cuda_graphs`) | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | `s2_rate` | `switch_rate` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal_bc_nominal` | 0.54 | 0.44 | 1.08 | 1.31 | 0.0% | 0.0% |
| `calibqd_nominal` | 1.89 | 1.08 | 7.20 | 8.82 | 0.0% | 0.0% |
| `calibqd_shifted` (explicit bank) | 9.75 | 2.12 | 35.78 | 42.92 | 37.3% | 1.7% |
| `calibqd_coupled_ridge_shifted` (`LatentActor`) | 6.96 | 1.57 | 27.33 | 29.72 | 23.3% | 1.0% |
| `calibqd_online_sgd_shifted` | 8.67 | 1.87 | 45.98 | 64.31 | 9.3% | 2.7% |
| `mpr_matched_shifted` | 8.58 | 2.50 | 30.05 | 36.02 | 40.3% | 1.7% |
| `direct_takeover_shifted` | 12.97 | 9.40 | 32.68 | 38.53 | 88.0% | 0.0% |
| `sp_mppi_s1_shifted` | 4.71 | 4.54 | 6.54 | 7.91 | 100.0% | 0.0% |
| `sp_mppi_s2_shifted` | 2.73 | 2.95 | 4.84 | 5.99 | 100.0% | 0.0% |

---

## 2. Step-by-Step Checklist After Europa Completes

- [ ] **Step 1 — Pull refreshed ablation and latency JSONs from Europa** (do NOT pass `--delete`, so local `latency_profile_gpu.json` stays intact; update `<user>@europa:<repo_path>`):
  ```bash
  rsync -avh --progress \
    <user>@europa:<repo_path>/outputs/ablations_heldout/ \
    outputs/ablations_heldout/
  ```
- [ ] **Step 2 — Verify all 8 refreshed Europa files arrived cleanly** (zero `NaN`, real Python `bool` in `calibration_4tasks_leakfree.json`, non-identical `qd_pac_mondrian` vs `qd_split_conformal`, and `shift_triggered=true` in CPU `latency_profile.json`):
  ```powershell
  .\.venv\Scripts\python.exe -c "
  import json
  from pathlib import Path

  abl = Path('outputs/ablations_heldout')
  expected = [
      'calibration_4tasks_leakfree.json',
      'detector_3way.json',
      'mpr_distillation.json',
      'online_adapter_cmp.json',
      'eta_with_refs.json',
      'td3bc_plugin.json',
      'qd_calibration_ablation.json',
      'latency_profile.json',
  ]
  for fn in expected:
      p = abl / fn
      assert p.is_file() and p.stat().st_size > 0, f'Missing/empty: {p}'
      data = json.loads(p.read_text('utf-8'))
      print(f'[OK] {fn:34s} ({p.stat().st_size/1024:6.1f} KB)')

  cal = json.loads((abl / 'calibration_4tasks_leakfree.json').read_text('utf-8'))
  sample_task = next(iter(cal['tasks'].values()))
  sample_pass = sample_task['seeds'][0]['w5']['strata_pass_090']
  assert isinstance(sample_pass, bool), f'Expected bool, got {type(sample_pass)}'
  print('[OK] calibration bool check:', type(sample_pass).__name__, sample_pass)

  qd = json.loads((abl / 'qd_calibration_ablation.json').read_text('utf-8'))
  diffs = []
  for t, td in qd['tasks'].items():
      a = td['arms']['qd_pac_mondrian']['summary']['mean_shifted_return']
      b = td['arms']['qd_split_conformal']['summary']['mean_shifted_return']
      diffs.append((t, round(a - b, 3)))
  print('[INFO] H=25 PAC - Split shifted return by task:', diffs)

  lat = json.loads((abl / 'latency_profile.json').read_text('utf-8'))
  for b_name, bd in lat['backends'].items():
      c_nom = bd['controllers']['calibqd_nominal']
      c_sh = bd['controllers']['calibqd_shifted']
      print(f'[INFO] {b_name}: nom p50={c_nom[\"p50_step_ms\"]:.2f}ms p95={c_nom[\"p95_step_ms\"]:.2f}ms | shifted p95={c_sh[\"p95_step_ms\"]:.2f}ms s2={c_sh[\"s2_rate\"]*100:.1f}% triggered={c_sh.get(\"shift_triggered\")}')
  "
  ```
- [ ] **Step 3 — Merge local RTX 5080 `gpu_cuda_graphs` into `outputs/ablations_heldout/latency_profile.json`**:
  ```powershell
  .\.venv\Scripts\python.exe -c "
  import json
  from pathlib import Path

  p_cpu = Path('outputs/ablations_heldout/latency_profile.json')
  p_gpu = Path('outputs/export/latency_profile_gpu_rtx5080_seed16.json')
  d = json.loads(p_cpu.read_text('utf-8'))
  g = json.loads(p_gpu.read_text('utf-8'))
  d['backends']['gpu_cuda_graphs'] = g['backends']['gpu_cuda_graphs']
  d['hardware']['local_gpu'] = g['hardware']
  p_cpu.write_text(json.dumps(d, indent=2) + '\n', encoding='utf-8')
  print('MERGED BACKENDS:', list(d['backends'].keys()))
  "
  ```
- [ ] **Step 4 — Run local manuscript sync** (clears the 36 local-only `[PENDING]` cells because `outputs/ablations/` and `outputs/walker2d_validation/` exist locally):
  ```powershell
  .\.venv\Scripts\python.exe manuscript/scripts/sync_results.py \
    --multiseed-dir outputs/benchmarks_heldout \
    --causal-dir outputs/ablations_heldout
  ```
- [ ] **Step 5 — Run local test and lint check** (optional full integration check if you plan to commit):
  ```powershell
  ruff check src tests scripts manuscript/scripts/sync_results.py
  .\.venv\Scripts\python.exe -m pytest tests/test_core.py tests/test_integration.py -q --tb=short -x
  ```
- [ ] **Step 6 — Inspect `manuscript/generated/sync_audit_summary.json` and decide venue / next stage**:
  - Check whether `qd_pac_mondrian` differs from `qd_split_conformal` at `H=25` and whether `CalibQD` CPU `p95`/`p99` meets latency goals.
  - Check `git status --short` and commit the verified local code + `common.sh` `nproc` fix before starting NeurIPS 2027 Stage-1 work.

---

## 3. Prompt for Local Agent After Syncing Europa Results

Paste this in a fresh local session right after `rsync` finishes:

```text
I synced the finished Europa `outputs/ablations_heldout/` files back to this local workstation.

Follow `after_europa_finish.md` Steps 2–6:
1. Run `/datacheck` on `outputs/ablations_heldout/` (confirm all 8 JSONs, `bool` types, `H=25` PAC vs Split difference in `qd_calibration_ablation.json`, and CPU `latency_profile.json` `shift_triggered=true`).
2. Merge `outputs/export/latency_profile_gpu_rtx5080_seed16.json` (`gpu_cuda_graphs`) into `outputs/ablations_heldout/latency_profile.json` without losing `cpu_1t` or `cpu_4t`.
3. Run `manuscript/scripts/sync_results.py --multiseed-dir outputs/benchmarks_heldout --causal-dir outputs/ablations_heldout` and verify zero `[PENDING]` cells in `manuscript/generated/sync_audit_summary.json`.
4. Run `/math-check` on the updated `qd_calibration_ablation.json`, `latency_profile.json`, and `sync_audit_summary.json` summary metrics.
5. Report exact numbers and flag any anomalies. Do not run any Git write commands.
```

---

## 4. NeurIPS 2027 Stage-1 Implementation Prompt (Fresh Session)

See `doc/neurips2027_design.md` for the locked specification (`IQL` Tier-1, constraint-aligned physical descriptors + conformal descriptor feasibility in Tier-2 `LatentActor`, validation-checked diagonal-affine Tier-3 adapter, Suite A + Suite B benchmarks, CPU-fast on Europa).

**Skills to include:** `graft`, `karpathy-guidelines`, `ponytail`, `tdd`, `math-check`, `datacheck`, `ml-engineer`, `science-code-interview`, `refactor`.

```text
Start a clean NeurIPS 2027 Stage-1 implementation of `CalibQD` based strictly on `doc/neurips2027_design.md`.

Use `graft` CLI first (`graft map`, `graft ask`, `graft callers`), and apply `/karpathy-guidelines`, `/ponytail`, `/tdd`, `/math-check`, `/datacheck`, `/ml-engineer`, `/science-code-interview`, and `/refactor`.
Optional: use `@[plugin:swarm]` with Gemini Neon (XHigh) workers on disjoint files.

Hard rules:
- Strictly zero simulator steps during offline training and QD evolution.
- Keep `configs/positive_eval_locked.json` (SHA-256 `e4b739ea15`) untouched; create a new config `configs/neurips2027_stage1.json` for Stage 1.
- Keep `calibqd.conformal.MondrianEnsembleCalibrator` and `calibqd.qd.UncertaintyCMAMAE` independent of `mujoco` and `minari`.
- Keep all code optimized for CPU-only Europa Linux runs (no new dependencies, preserve LF on `scripts/linux/*.sh`, respect `apply_torch_thread_env()`).
- Write a short plan (files, changes, checks) and wait for my OK before editing more than 1 file or 30 lines.
- Git: read-only (leave all changes uncommitted).

Stage-1 scope from `doc/neurips2027_design.md`:
1. Tier 1 (`IQL`): Connect existing `train_iql_policy` (`src/calibqd/policy.py`, using `Episode.truncated` + `ignore_timeouts=True`) into `scripts/run_benchmark.py` and config, with checkpoint caching (`iql.pt`). Verify IQL matches or beats BC across tasks with zero collapse.
2. Tier 2 (Conformal descriptor feasibility + `LatentActor`):
   - Implement constraint-aligned physical descriptors (locomotion `[forward velocity, RMS torque effort]`, Pen `[log pen speed, RMS action effort]`, Ant `[true +x front/back torque share, true +y left/right torque share]` verified against live `qpos0`!) and bump disk-cache key/version so stale `.npz` caches never collide.
   - Extend `MondrianEnsembleCalibrator` / `fit_calibrators` with per-dimension descriptor error calibration `u_desc_cal^(H)` (Beta-Binomial PAC at `H=25` via `use_pac_horizons=(w, H)`).
   - Default to distilled `LatentActor` (`use_explicit_elite_bank = false`), filter elites by `d_hat + u_desc_cal^(H) <= c_max`, and pick max calibrated UCB.
3. Tier 3 (Validation-checked diagonal-affine adapter + immediate shift fallback):
   - Default `adapter_type = "diagonal_affine"` and `tier2_defer_mppi_on_reject = false`.
   - Apply the adapter only when rolling 1-step OOS prediction MSE strictly beats nominal state-delta anchor MSE.
4. Dual Evaluation Suite & CPU-fast Baselines:
   - Add Suite A (test-time behavioral and action-budget constraints, persistent + sudden onset: speed cap, RMS torque cap, joint cap, Pen speed/effort caps, Ant front/left torque-share caps) with constrained return, violation rate (%), feasibility-weighted return, `Sw%`, `S2%`, and ms/step.
   - Add main CPU-fast baselines: `Action-Projected IQL`, `Behavior-Conditioned IQL (RvS)`, `MOBILE`/`MOPO`, `Constrained Closed-Loop SP-MPPI`, `2-Tier Direct Takeover`, and `Uncalibrated Offline QD`.
5. Europa Stage-1 launcher & verification:
   - Add a Stage-1 command/config for `seeds 0..2` on `walker2d`, `halfcheetah`, `ant` (`--parallel --threads 1 --seed-workers 3` or Europa-optimal sizing).
   - Verify with `/math-check` (Theorem 1 & 2 finite-sample bounds, descriptor units/signs, IQL, MSE check), `/science-code-interview` (Suite A physical units and `qpos0` checks), `pytest tests/test_core.py -q --tb=short -x`, `ruff check`, and `mujoco`/`minari` isolation.
```
