# CalibQD Explained Simply

Offline continuous-control policies act in sub-millisecond time yet degrade when body mass, ground friction, or joint strength shifts at test time. Always-on trajectory optimization (`MPPI`) adds step latency and destabilizes nominal locomotion under world-model drift.

**CalibQD** separates offline skill discovery from online fast-slow control. Offline, it builds a library of backup skills inside a learned simulator while filtering out hallucinated behaviors. Online, it runs one fast policy by default, detects dynamics shifts via conformal CUSUM, switches to a safer backup skill when justified, and falls back to coupled random-feature ridge RA-MPPI when no archive backup suffices.

---

## How CalibQD Works in Five Steps

```mermaid
flowchart LR
    D["Offline Logs (Minari)"] --> WM["1. World Model (world_model.py)"]
    WM --> CAL["2. Conformal Tables (conformal.py)"]
    CAL --> QD["3. Offline CMA-MAE (qd.py)"]
    QD --> ACT["4. Explicit Bank or Actor (policy.py / baselines.py)"]
    ACT --> RUN["5. Online Controller (agent.py)"]

    RUN -->|"Nominal / clean window"| S1["Tier 1: Fast Policy"]
    RUN -->|"Alarm + justified backup"| NS["Tier 2: Backup Switch (UCB)"]
    RUN -->|"Brief stabilize / OOS"| S2["Tier 3: Coupled-Ridge RA-MPPI"]
```

1. **World model (`world_model.py`):** Trains a shared-encoder, $K{=}8$ value-predictive latent ensemble (`ValueEnsemble`) on logged multi-style episodes with train-only normalizers, paired with a detached $K{=}8$ state-delta ensemble (`StateDeltaEnsemble`) whose gradients never enter the latent encoder.
2. **Paired-horizon conformal scaling (`conformal.py`):** Fits quadrature medians, spread floors, Mondrian bin edges, and signal choice strictly on $\mathcal{D}_{\text{val}}^{\text{wm}}$, then calibrates one slice per held-out episode in $\mathcal{D}_{\text{cal}}$ at two horizons: Beta-Binomial Mondrian PAC at $w{=}5$ for online monitoring and Monte Carlo split conformal at $H{=}25$ for repertoire search.
3. **Decoupled-prior repertoire search (`qd.py`):** Keeps expert raw-state BC ($\pi_{\text{nom}}$) in nominal cell `0`, while a width-256 return-weighted raw-state prior ($\pi_{\text{prior}}$) anchors `CMA-MAE` residuals across horizon-matched train-only descriptor bounds (`16` start states plus `16` mid-trajectory states). Candidates maximize an LCB objective and drop out when calibrated uncertainty exceeds $u_{\max}$.
4. **Repertoire execution (`policy.py`, `baselines.py`):** Supports direct execution of the explicit elite bank (`MatchedMultiPolicyRouterBaseline`, default in the locked config for zero distillation fidelity loss) or compression into one descriptor-conditioned residual actor (`LatentActor`, matching explicit-elite latency on CUDA Graphs).
5. **Three-tier online control (`adapters.py`, `detector.py`, `mppi.py`, `agent.py`):** Runs `ShiftDetector` (policy-invariant `conformal_dyn` CUSUM with symmetric alert exit), `Tier2Selector` (horizon-normalized adapted UCB, differential uncertainty margin, two-niche adapted nominal probing under clean dynamics), `CoupledFeatureRidgeAdapter` (closed-form random-feature ridge with static CUDA-Graph buffers), and `mppi.py` (prior-anchored RA-MPPI with exact sample-0 prior inclusion and deferred reject scheduling).

---

## Module Map (Decoupled Lower-Triangular DAG)

| File | Key Symbols | Purpose | Needs MuJoCo? |
| :--- | :--- | :--- | :---: |
| `src/calibqd/config.py` | `CalibQDConfig`, `AgentConfig` | Immutable typed configs and JSON load/save | No |
| `src/calibqd/conformal.py` | `MondrianEnsembleCalibrator` | Leak-free paired $(w, H)$ Mondrian PAC / split calibration and `conformal_dyn` p-values | No |
| `src/calibqd/world_model.py` | `ValueEnsemble`, `StateDeltaEnsemble` | Batched latent world model + detached state-delta ensemble | No |
| `src/calibqd/_runtime.py` | `_can_use_cuda_graph`, `_capture_cuda_graph`, `_align_flat_tensor` | Shared device/dtype alignment and CUDA-Graph capture helpers | No |
| `src/calibqd/qd.py` | `UncertaintyCMAMAE`, `evolve_repertoire` | GPU-batched LCB `CMA-MAE` with $u_{\max}$ filtering | No |
| `src/calibqd/policy.py` | `BaseBCPolicy`, `LatentActor`, `train_td3bc_policy` | Filtered BC, return-weighted prior, actor distillation, TD3+BC | No |
| `src/calibqd/adapters.py` | `ResidualDynamicsAdapter`, `CoupledFeatureRidgeAdapter`, `OnlineSGDDynamicsAdapter` | Online residual dynamics adapters with static CUDA-Graph buffers | No |
| `src/calibqd/mppi.py` | `score_mppi_batch`, `run_mppi_plan_with_mean`, `run_mppi_plan` | Prior-anchored CUDA-Graphed uncertainty-penalized RA-MPPI | No |
| `src/calibqd/detector.py` | `ShiftDetector`, `Tier2Selector`, `select_ucb_index` | Conformal shift monitoring and Tier-2 UCB backup selection | No |
| `src/calibqd/agent.py` | `DualProcessAgent`, `StepInfo` | Three-tier online controller coordination and unified niche rollouts | No |
| `src/calibqd/baselines.py` | `AlwaysOnMPCBaseline`, `DirectTakeoverBaseline`, `MatchedMultiPolicyRouterBaseline`, `MultiPolicyRouterBaseline` | Matched baselines delegating shared control logic to `DualProcessAgent` | No |
| `src/calibqd/checkpoints.py` | `save_*_stage`, `load_*_stage` | 5-stage SHA-256 checkpoint cache | No |
| `src/calibqd/datasets.py` | `FastHorizonSampler`, `split_episodes`, `compute_train_desc_ranges`, `ant_descriptor` | Episode splits (`70/15/15`), GPU sampling, horizon-matched descriptor bounds | Lazy |
| `src/calibqd/environments.py` | `DynamicsPerturbation`, `MODERATE_PERTURBATIONS`, `get_task_perturbations` | Physics shifts (`standard`, `moderate`, `faults`, `all`, `full`) and timed rollouts | Lazy |
| `src/calibqd/metrics.py` | `fit_calibrators`, `evaluate_uncertainty_ranking`, `paired_permutation_pvalue` | Calibration fitting, ranking, CIs, and exact sign-flip significance tests | No |
| `src/calibqd/cli.py` | `calibqd check-env`, `calibqd verify-config` | Environment and config verification CLI | No |
| `scripts/` | `run_benchmark.py`, `run_causal_ablations.py`, `profile_latency.py`, `run_ablations.py`, `run_validation.py` | Multi-seed benchmark, causal ablation, latency profiling, and `scripts/linux/` launchers | Yes |

For exact locked hyperparameters, formal scope, and benchmark design, see [design.md](design.md) and [manuscript/main.tex](../manuscript/main.tex).
