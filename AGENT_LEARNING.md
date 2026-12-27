# Agent Learnings (`AGENT_LEARNING.md`)

Durable engineering and research lessons for `CalibQD`.

- **L-01 | Verify citations against live APIs**
  - Query `export.arxiv.org`, `api.crossref.org`, or `api.github.com` directly before adding any BibTeX entry; never rely on search snippets.

- **L-02 | Windows RTX 5080 stack and verified `Minari` splits**
  - Default Windows PyPI `torch` is CPU-only; install from `--index-url https://download.pytorch.org/whl/cu130` inside a `uv` Python `3.12` venv.
  - Use verified dense-reward multi-policy datasets (`70/15/15` train/cal/test): `mujoco/{walker2d,hopper,halfcheetah,ant}/{simple,medium,expert}-v0` (`3,000–4,365` eps) and `D4RL/pen/cloned-v2` (`3,736` eps). Sparse `AntMaze` fails under MC return regression and requires TD value stitching.

- **L-03 | Train-only normalization and detached state-delta ensembles**
  - Fit observation, state-delta, reward, return, and auxiliary normalizers strictly on $\mathcal{D}_{\text{train}}^{\text{wm}}$ and keep $K{=}8$ batched heads (`torch.bmm`).
  - Keep `StateDeltaEnsemble` detached from the latent encoder so state-space divergence guides short-horizon ranking without hurting latent value planning.

- **L-04 | Leak-free paired-horizon conformal calibration**
  - Fit quadrature medians, spread floors, Mondrian bin edges, and signal selection strictly on $\mathcal{D}_{\text{val}}^{\text{wm}}$, then calibrate on one slice per episode in $\mathcal{D}_{\text{cal}}$ (`min_stratum_episodes=40`, symmetric external bin-edge fallback across PAC and split).
  - Match spread and calibration method to horizon: state-anchored value spread + Beta-Binomial PAC (`pac_delta = 0.10`) at $w{=}5$; latent value spread + $t{=}0$ Monte Carlo return split conformal ($\alpha{=}0.10$) at $H{=}25$.
  - On 45-dim `AdroitHandPen-v2`, use non-saturating log-velocity descriptors (`pen_descriptor`) and horizon-matched train-only descriptor bounds (`compute_train_desc_ranges`).

- **L-05 | Decoupled raw-state return-weighted priors and explicit elite bank**
  - Anchoring `CMA-MAE` directly on narrow top-20% $\pi_{\text{nom}}$ traps fill and induces uncertainty exploitation; using an unweighted latent prior causes seed collapses on `Hopper-v5`.
  - Using a width-256 raw-state return-weighted prior ($\beta{=}1.5$, conditioned on $\pi_{\text{nom}}$ coverage $< 40\%$), `16` initial + `16` mid-trajectory start states, and horizon-matched train-only descriptor bounds prevents archive collapse.
  - Always put `_EliteBankActor` in `.eval()` mode (`MatchedMultiPolicyRouterBaseline`): omitting `.eval()` broke the CUDA-Graph guard and produced an artificial `1.6–2.7×` GPU latency gap against distilled `LatentActor`. With `.eval()` fixed, the explicit elite bank matches CUDA-Graph speed with zero distillation fidelity loss (`use_explicit_elite_bank = true`).

- **L-06 | Policy-invariant shift detection, rollback, and RA-MPPI**
  - Retaining stale nominal $V_{\text{nom}}$ during adapted backup scoring reverses rankings under shift; horizon-normalized adapted reward $R_{2w} / (1 - \gamma^{2w})$ removes this bias.
  - Use policy-invariant `conformal_dyn` CUSUM with symmetric alert exit, disabled extreme TD bypass, differential uncertainty switching ($\eta_{\text{sw}}{=}1.5$), deferred reject MPPI (`tier2_defer_mppi_on_reject = true`) with cooldown (`2` windows), and nominal probing conditioned on clean dynamics (`probe_require_nominal_dyn_clean = true`) to align with the Lean rollback invariant.
  - Include exact `a_prior` as MPPI sample `0`, decouple softmax temperature from prior weight, enable drift-adaptive prior decay only after `15` adapter steps, and fix `AlwaysOnMPCBaseline` `replan_stride >= 2` receding-horizon shape slicing.

- **L-07 | MuJoCo physics perturbation and evaluation-seed hygiene**
  - Never call `mujoco.mj_setConst(model, data)` on live `data` mid-episode (resets `qpos` to `qpos0`); run `mj_setConst` on a scratch `MjData(model)` then call `mj_forward(model, data)`.
  - For MuJoCo position-servo actuators (`AdroitHandPen-v2`), scale `gainprm[:, 0]` and `biasprm[:, 1]` together under `actuator_0.7x` to preserve rest-angle equilibrium.
  - Use `seed * 1000 + 500 + ep_idx` (never `seed + 500 + ep_idx`) so consecutive seeds draw disjoint evaluation episodes.

- **L-08 | Decoupled module structure and CUDA-Graphed coupled adaptation**
  - Keep runtime utilities (`_runtime.py`), online adapters (`adapters.py`), MPPI (`mppi.py`), shift detection (`detector.py`), controller coordination (`agent.py`), and baselines (`baselines.py`) in a strictly lower-triangular DAG with zero circular imports and zero duplicated controller loops.
  - `CoupledFeatureRidgeAdapter` captures cross-joint dynamics coupling via closed-form random-feature ridge and exports static MLP buffers for CUDA-Graph replay (both `CoupledFeatureRidgeAdapter` and `OnlineSGDDynamicsAdapter` run inside static-buffer CUDA Graphs).
