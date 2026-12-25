# CalibQD Explained Simply

Offline continuous-control policies act in sub-millisecond time yet degrade when body mass, ground friction, or joint strength shifts at test time. Always-on trajectory optimization (`MPPI`) adds step latency and destabilizes nominal locomotion under world-model drift.

**CalibQD** separates offline skill discovery from online fast-slow control. Offline, it builds a library of backup skills inside a learned simulator while filtering out hallucinated behaviors. Online, it runs one fast policy by default, applies brief adapted planning on alarms, switches to a safer backup skill when justified, and returns to the nominal policy once it wins again.

---

## How CalibQD Works in Five Steps

```mermaid
flowchart LR
    D["Offline Logs (Minari)"] --> WM["1. World Model (world_model.py)"]
    WM --> CAL["2. Conformal Tables (conformal.py)"]
    CAL --> QD["3. Offline CMA-MAE (qd.py)"]
    QD --> ACT["4. Distilled Actor (policy.py)"]
    ACT --> RUN["5. Online Controller (agent.py)"]

    RUN -->|"Nominal / clean window"| S1["Tier 1: Fast Policy"]
    RUN -->|"Alarm + justified backup"| NS["Tier 2: Backup Switch (UCB)"]
    RUN -->|"Brief stabilize / OOS"| S2["Tier 3: Drift-Adaptive RA-MPPI"]
```

1. **World model (`world_model.py`):** Trains a shared-encoder, $K{=}8$ value-predictive latent ensemble (`ValueEnsemble`) on logged multi-style episodes with train-only normalizers, paired with a detached $K{=}8$ state-delta ensemble (`StateDeltaEnsemble`) whose gradients never enter the latent encoder.
2. **Paired-horizon conformal scaling (`conformal.py`):** Fits quadrature medians, spread floors, stratum bin edges, and signal choice strictly on $\mathcal{D}_{\text{val}}^{\text{wm}}$, then calibrates one slice per held-out episode in $\mathcal{D}_{\text{cal}}$ at two horizons: Beta-Binomial Mondrian PAC at $w{=}5$ for online monitoring and Monte Carlo split conformal at $H{=}25$ for repertoire search.
3. **Decoupled-prior repertoire search (`qd.py`):** Keeps expert raw-state BC ($\pi_{\text{nom}}$) in nominal cell `0`, while a width-256 return-weighted raw-state prior ($\pi_{\text{prior}}$) anchors `CMA-MAE` residuals across train-only descriptor bounds ($16$ start states). Candidates maximize an LCB objective and drop out when calibrated uncertainty exceeds $u_{\max}$.
4. **Single-actor distillation (`policy.py`):** Compresses all evolved elites into one descriptor-conditioned residual actor (`LatentActor`) with negligible return loss (`1%–3%`) and `1.6–2.7×` lower online latency than explicit-elite routing.
5. **Three-tier online control (`agent.py`):** Runs `ShiftDetector` (conformal TD, unconditional Bonferroni CUSUM, per-stratum dynamics RMSE), `Tier2Selector` (horizon-normalized adapted UCB, uncertainty-scaled switch margin, two-niche adapted nominal probing), and `ResidualDynamicsAdapter` + drift-adaptive `RA-MPPI` (`Tier-3-first` stabilization).

---

## Module Map

| File | Key Symbols | Purpose | Needs MuJoCo? |
| :--- | :--- | :--- | :---: |
| `src/calibqd/config.py` | `CalibQDConfig` | Dataclasses and JSON load/save for pinned runs | No |
| `src/calibqd/conformal.py` | `MondrianEnsembleCalibrator` | Leak-free paired $(w, H)$ Mondrian PAC / split calibration | No |
| `src/calibqd/world_model.py` | `ValueEnsemble`, `StateDeltaEnsemble` | Batched latent world model + detached state-delta watchdog | No |
| `src/calibqd/qd.py` | `UncertaintyCMAMAE`, `evolve_repertoire` | GPU-batched LCB `CMA-MAE` with $u_{\max}$ filtering | No |
| `src/calibqd/policy.py` | `BaseBCPolicy`, `LatentActor`, `train_td3bc_policy` | Filtered BC, return-weighted prior, actor distillation, TD3+BC | No |
| `src/calibqd/agent.py` | `DualProcessAgent`, `ShiftDetector`, `Tier2Selector`, `ResidualDynamicsAdapter` | Online 3-tier control, diagonal-affine adapter, CUDA-Graph RA-MPPI | No |
| `src/calibqd/baselines.py` | `AlwaysOnMPCBaseline`, `DirectTakeoverBaseline`, `MatchedMultiPolicyRouterBaseline`, `OnlineSGDDynamicsAdapter` | Matched baselines and online SGD adapter | No |
| `src/calibqd/checkpoints.py` | `save_*_stage`, `load_*_stage` | 5-stage SHA-256 checkpoint cache | No |
| `src/calibqd/datasets.py` | `FastHorizonSampler`, `split_episodes`, `compute_train_desc_ranges` | Episode-level splits, GPU sampling, train-only descriptor bounds | Lazy |
| `src/calibqd/environments.py` | `DynamicsPerturbation`, `PerturbedMuJoCoWrapper`, `evaluate_agent_in_env` | Physics shifts (including position-servo scaling) and timed rollouts | Lazy |
| `src/calibqd/metrics.py` | `fit_calibrators`, `evaluate_uncertainty_ranking`, `paired_permutation_pvalue` | Calibration fitting, ranking, CIs, and significance tests | No |
| `src/calibqd/cli.py` | `calibqd check-env`, `calibqd verify-config` | Environment and config verification CLI | No |
| `scripts/` | `run_benchmark.py`, `run_m3_ablations.py`, `profile_latency.py`, `run_ablations.py`, `run_validation.py` | Multi-seed benchmark, causal ablation, and latency runners | Yes |

For exact locked hyperparameters, formal scope, and held-out `6..11` results, see [design.md](design.md) and [manuscript/main.tex](../manuscript/main.tex).
