# Agent Learnings (`AGENT_LEARNING.md`)

Durable engineering and research lessons for `CalibQD`.

- **L-01 | Verify citations against live APIs**
  - Query `export.arxiv.org`, `api.crossref.org`, or `api.github.com` directly before adding any BibTeX entry; never rely on search snippets.

- **L-02 | Windows RTX 5080 stack and verified `Minari` splits**
  - Default Windows PyPI `torch` is CPU-only; install from `--index-url https://download.pytorch.org/whl/cu130` inside a `uv` Python `3.12` venv.
  - Use verified dense-reward multi-policy datasets: `mujoco/{walker2d,hopper,halfcheetah}/{simple,medium,expert}-v0` (`3,000–4,365` eps) and `D4RL/pen/cloned-v2` (`3,736` eps). Sparse `AntMaze` fails under MC return regression and requires TD value stitching.

- **L-03 | Train-only normalization and detached state-delta ensembles**
  - Fit observation, state-delta, reward, return, and auxiliary normalizers strictly on $\mathcal{D}_{\text{train}}^{\text{wm}}$ and keep $K{=}8$ batched heads (`torch.bmm`).
  - Keep `StateDeltaEnsemble` detached from the latent encoder so state-space divergence guides short-horizon ranking without hurting latent value planning.

- **L-04 | Leak-free paired-horizon conformal calibration**
  - Fit quadrature medians, spread floors, Mondrian bin edges, and signal selection (`--uncertainty-source auto`) strictly on $\mathcal{D}_{\text{val}}^{\text{wm}}$, then calibrate on one slice per episode in $\mathcal{D}_{\text{cal}}$.
  - Match spread and calibration method to horizon: state-anchored value spread + Beta-Binomial PAC (`pac_delta = 0.10`) at $w{=}5$; latent value spread + $t{=}0$ Monte Carlo return split conformal ($\alpha{=}0.10$) at $H{=}25$.
  - On 45-dim `AdroitHandPen-v2`, coordinate-mean state-delta spread dilutes ranking; validation-set `auto` selection picks `value` on `6/6` held-out seeds ($\rho{=}0.693$).

- **L-05 | Decoupled raw-state return-weighted priors and train-only descriptor bounds**
  - Anchoring `CMA-MAE` directly on narrow top-20% $\pi_{\text{nom}}$ traps fill and induces uncertainty exploitation; using an unweighted latent prior causes seed collapses on `Hopper-v5`.
  - Using a width-256 raw-state return-weighted prior ($\beta{=}1.5$, conditioned on $\pi_{\text{nom}}$ coverage $< 40\%$), `16` start states, and train-only 2nd--98th percentile descriptor bounds eliminates archive collapse across all four tasks (`66.8–70.8` locomotion elites, `18.3` on `Pen`).
  - Single-factor distillation (`LatentActor` vs `MatchedMultiPolicyRouterBaseline`) matches explicit-elite return within `1%–3%` at `1.6–2.7×` lower latency.

- **L-06 | Prevent switch-lock and stale-$V_{\text{nom}}$ ranking reversals online**
  - Retaining stale nominal $V_{\text{nom}}$ during adapted backup scoring reverses rankings under shift; horizon-normalized adapted reward $R_{2w} / (1 - \gamma^{2w})$ removes this bias.
  - Preventing nominal switch-lock requires three guards together: uncertainty-scaled switch dominance ($\eta_{\text{sw}}{=}2.0$), brief Tier-3-first stabilization ($10$ steps), and periodic 2-niche adapted nominal probing (`every 2 windows`). This lifts held-out nominal parity to `96.7%–99.5%` across all four tasks.
  - Keep warm-started MPPI prior weight at `35.0` ($\sigma{=}0.12$, matched stride `2`) with drift-adaptive relaxation (`decay = 4.0`); weakening base prior weight destabilizes both `SP-MPPI` and nominal `RA-MPPI`.

- **L-07 | MuJoCo physics perturbation pitfalls**
  - Never call `mujoco.mj_setConst(model, data)` on live `data` mid-episode (resets `qpos` to `qpos0`); run `mj_setConst` on a scratch `MjData(model)` then call `mj_forward(model, data)`.
  - For MuJoCo position-servo actuators (`AdroitHandPen-v2`), scale `gainprm[:, 0]` and `biasprm[:, 1]` together under `actuator_0.7x` to preserve rest-angle equilibrium.

- **L-08 | Windows Blackwell CUDA Graphs, GC safety, and adapter compute trade-offs**
  - Strict-FP32 manual `CUDAGraph` (side-stream warmup, RNG outside capture, fused finiteness checks, `cuda_graph_capture_guard()` pausing cyclic GC, `weakref` cache eviction) avoids WDDM launch overhead with bit-exact parity (`torch.compile`, `TF32`, and `AMP` either fail or drift on Windows Blackwell).
  - Diagonal-affine ridge scaling ($g \in [0.2, 1.5]$) stays CUDA-Graph compatible but misses cross-joint coupling on `HalfCheetah-v5`. Online residual-MLP SGD doubles `HalfCheetah` persistent return (`296.2 -> 592.6`) yet breaks CUDA Graphs (`8.4×` GPU $p_{95}$ tail latency).
  - On CPU budgets (`1`–`4` threads), cutting Tier 3 delivers `2.7–3.5×` mean (`33–76×` median) speedup over stride-2 `SP-MPPI`.
