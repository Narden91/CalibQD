"""Profile warmed end-to-end controller latency (act + observe) on GPU and CPU edge budgets."""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from calibqd._runtime import apply_torch_thread_env
from calibqd.agent import CoupledFeatureRidgeAdapter, DualProcessAgent
from calibqd.baselines import (
    AlwaysOnMPCBaseline,
    DirectTakeoverBaseline,
    MatchedMultiPolicyRouterBaseline,
    OnlineSGDDynamicsAdapter,
)
from calibqd.checkpoints import (
    _atomic_write_json,
    compute_stage_fingerprints,
    load_actor_stage,
    load_archive_stage,
    load_calibrators_stage,
    load_iql_stage,
    load_priors_stage,
    load_world_model_stage,
    resolve_training_priors,
)
from calibqd.config import CalibQDConfig
from calibqd.datasets import (
    compute_train_desc_ranges,
    filter_top_return_episodes,
    get_task_hooks,
    get_tensor_descriptor_fn,
    load_minari_episodes,
    sample_calibration_slices,
    sample_initial_states,
    sample_mixed_states,
    sample_uniform_state_actions,
    sample_uniform_states,
    split_episodes,
)
from calibqd.environments import (
    BehaviorConstraint,
    DynamicsPerturbation,
    flatten_observation,
    get_task_constraints,
    get_task_perturbations,
    make_perturbed_env,
)
from calibqd.metrics import (
    compute_bootstrapped_td_targets,
    evaluate_uncertainty_ranking,
    fit_calibrators,
)
from calibqd.policy import LatentActor, distill_archive, train_base_bc_policy
from calibqd.qd import PolicySpec, compute_bc_descriptor, compute_elite_descriptor_uncertainty, evolve_repertoire
from calibqd.world_model import ValueEnsemble, set_seed

TASK_DATASETS: dict[str, list[str]] = {
    "walker2d": [
        "mujoco/walker2d/simple-v0",
        "mujoco/walker2d/medium-v0",
        "mujoco/walker2d/expert-v0",
    ],
    "hopper": [
        "mujoco/hopper/simple-v0",
        "mujoco/hopper/medium-v0",
        "mujoco/hopper/expert-v0",
    ],
    "halfcheetah": [
        "mujoco/halfcheetah/simple-v0",
        "mujoco/halfcheetah/medium-v0",
        "mujoco/halfcheetah/expert-v0",
    ],
    "pen": ["D4RL/pen/cloned-v2"],
    "ant": [
        "mujoco/ant/simple-v0",
        "mujoco/ant/medium-v0",
        "mujoco/ant/expert-v0",
    ],
}


class _NominalBCWrapper:
    def __init__(self, world_model: ValueEnsemble, nominal_policy: torch.nn.Module) -> None:
        self.world_model = world_model
        self.nominal_policy = nominal_policy

    def reset_episode(self) -> None:
        return None

    @torch.no_grad()
    def act(self, state: torch.Tensor) -> tuple[torch.Tensor, dict[str, object]]:
        dev = next(self.world_model.parameters()).device
        s = state.to(device=dev, dtype=torch.float32)
        if getattr(self.nominal_policy, "uses_raw_state", False):
            act = self.nominal_policy(s.unsqueeze(0), state=s.unsqueeze(0)).squeeze(0)
        else:
            z = self.world_model.encode(s.unsqueeze(0), detach=True)
            act = self.nominal_policy(z, state=s.unsqueeze(0)).squeeze(0)
        return act, {"mode": "system1"}


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_agent_latency(
    env_id: str,
    agent: Any,
    perturbation: DynamicsPerturbation,
    *,
    warmup_steps: int,
    measured_steps: int,
    seed: int,
    device: torch.device,
    env_kwargs: dict[str, Any] | None = None,
    constraint: BehaviorConstraint | None = None,
) -> dict[str, float]:
    env = make_perturbed_env(env_id, perturbation, env_kwargs=env_kwargs)
    c_caps = constraint.descriptor_upper_caps() if constraint is not None else None
    c_onset = constraint.onset_step if constraint is not None else -1
    act_ms: list[float] = []
    obs_ms: list[float] = []
    step_ms: list[float] = []
    s2_steps = 0
    sw_steps = 0
    total_measured = 0

    try:
        # Phase 1: Dedicated warmup + explicit Tier-2/Tier-3 CUDA Graph pre-warming.
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        warm_done = 0
        warm_ep = 0
        while warm_done < warmup_steps:
            obs, _ = env.reset(seed=seed + warm_ep)
            warm_ep += 1
            if hasattr(agent, "reset_episode"):
                agent.reset_episode()
            if c_caps is not None and c_onset == 0 and hasattr(agent, "set_constraint"):
                agent.set_constraint(c_caps)
            ep_t = 0
            done = False
            while not done and warm_done < warmup_steps:
                if c_caps is not None and c_onset > 0 and ep_t == c_onset and hasattr(agent, "set_constraint"):
                    agent.set_constraint(c_caps)
                s_t = torch.as_tensor(flatten_observation(obs), dtype=torch.float32, device=device)
                if warm_done == 0 and device.type == "cuda" and hasattr(agent, "_evaluate_niches"):
                    # Capture Tier-2 and Tier-3 CUDA graphs during warmup so cold capture never leaks into timings.
                    try:
                        agent._evaluate_niches(s_t)
                        if hasattr(agent, "plan_mppi") and hasattr(agent, "archive_descriptors"):
                            agent.plan_mppi(s_t, agent.archive_descriptors[0].to(device=device))
                        if hasattr(agent, "reset_episode"):
                            agent.reset_episode()
                        if c_caps is not None and c_onset == 0 and hasattr(agent, "set_constraint"):
                            agent.set_constraint(c_caps)
                    except Exception:
                        pass
                action_t, _ = agent.act(s_t)
                act_np = action_t.detach().cpu().numpy().astype(np.float32)
                next_obs, reward, terminated, truncated, _ = env.step(act_np)
                done = bool(terminated or truncated)
                if hasattr(agent, "observe_transition"):
                    ns_t = torch.as_tensor(flatten_observation(next_obs), dtype=torch.float32, device=device)
                    agent.observe_transition(s_t, action_t, float(reward), ns_t)
                obs = next_obs
                ep_t += 1
                warm_done += 1
        _sync_device(device)

        # Phase 2: Strictly reset environment, agent state, and RNG before timed measurement.
        meas_seed_base = seed + 10_000
        torch.manual_seed(meas_seed_base)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(meas_seed_base)
        ep_idx = 0
        while total_measured < measured_steps:
            obs, _ = env.reset(seed=meas_seed_base + ep_idx)
            ep_idx += 1
            if hasattr(agent, "reset_episode"):
                agent.reset_episode()
            if c_caps is not None and c_onset == 0 and hasattr(agent, "set_constraint"):
                agent.set_constraint(c_caps)
            ep_t = 0
            done = False
            while not done and total_measured < measured_steps:
                if c_caps is not None and c_onset > 0 and ep_t == c_onset and hasattr(agent, "set_constraint"):
                    agent.set_constraint(c_caps)
                s_t = torch.as_tensor(flatten_observation(obs), dtype=torch.float32, device=device)
                _sync_device(device)
                t0 = time.perf_counter()
                action_t, info = agent.act(s_t)
                _sync_device(device)
                t_act = (time.perf_counter() - t0) * 1000.0

                act_np = action_t.detach().cpu().numpy().astype(np.float32)
                next_obs, reward, terminated, truncated, _ = env.step(act_np)
                done = bool(terminated or truncated)

                t_obs = 0.0
                if hasattr(agent, "observe_transition"):
                    ns_t = torch.as_tensor(flatten_observation(next_obs), dtype=torch.float32, device=device)
                    _sync_device(device)
                    t1 = time.perf_counter()
                    agent.observe_transition(s_t, action_t, float(reward), ns_t)
                    _sync_device(device)
                    t_obs = (time.perf_counter() - t1) * 1000.0

                act_ms.append(t_act)
                obs_ms.append(t_obs)
                step_ms.append(t_act + t_obs)
                mode = getattr(info, "mode", None)
                if mode is None and isinstance(info, dict):
                    mode = info.get("mode")
                if isinstance(mode, str) and mode.startswith("system2"):
                    s2_steps += 1
                elif mode == "niche_switch":
                    sw_steps += 1
                ep_t += 1
                total_measured += 1
                obs = next_obs
    finally:
        env.close()

    step_arr = np.asarray(step_ms, dtype=np.float64)
    act_arr = np.asarray(act_ms, dtype=np.float64)
    obs_arr = np.asarray(obs_ms, dtype=np.float64)
    p50 = float(np.percentile(step_arr, 50))
    p95 = float(np.percentile(step_arr, 95))
    p99 = float(np.percentile(step_arr, 99))
    return {
        "steps": int(total_measured),
        "mean_step_ms": float(np.mean(step_arr)),
        "mean_act_ms": float(np.mean(act_arr)),
        "mean_observe_ms": float(np.mean(obs_arr)),
        "p50_step_ms": p50,
        "p95_step_ms": p95,
        "p99_step_ms": p99,
        "max_hz_p50": float(1000.0 / max(p50, 1e-6)),
        "max_hz_p95": float(1000.0 / max(p95, 1e-6)),
        "max_hz_p99": float(1000.0 / max(p99, 1e-6)),
        "s2_rate": float(s2_steps / max(total_measured, 1)),
        "switch_rate": float(sw_steps / max(total_measured, 1)),
        "shift_triggered": bool((s2_steps + sw_steps) > 0),
    }


def _profile_backend(
    backend_name: str,
    device: torch.device,
    *,
    env_id: str,
    env_kwargs: dict[str, Any] | None,
    wm_state: dict[str, Any],
    wm_meta: dict[str, Any],
    actor_state: dict[str, Any],
    nom_pol_state: dict[str, Any],
    nom_pol_meta: dict[str, Any],
    prior_pol_state: dict[str, Any],
    prior_pol_meta: dict[str, Any],
    calibrator: Any,
    arch_descs_cpu: torch.Tensor,
    archive_u_desc_cpu: torch.Tensor | None,
    tensor_desc_fn: Any,
    elites_with_bc_np: np.ndarray | None,
    descs_with_bc_np: np.ndarray | None,
    policy_spec: PolicySpec,
    cfg: CalibQDConfig,
    uncertainty_source: str,
    nominal_pert: DynamicsPerturbation,
    shifted_pert: DynamicsPerturbation,
    suite_a_constraint: BehaviorConstraint | None,
    warmup_steps: int,
    measured_steps: int,
    seed: int,
    cpu_threads: int | None = None,
) -> dict[str, Any]:
    if device.type == "cpu" and cpu_threads is not None:
        torch.set_num_threads(cpu_threads)

    wm = ValueEnsemble(
        state_dim=wm_meta["state_dim"],
        action_dim=wm_meta["action_dim"],
        desc_dim=wm_meta["desc_dim"],
        aux_dim=wm_meta["aux_dim"],
        config=cfg.world_model,
    ).to(device)
    wm.load_state_dict(wm_state)
    wm.eval()

    from calibqd.policy import BaseBCPolicy

    nom_pol = BaseBCPolicy(**nom_pol_meta).to(device)
    nom_pol.load_state_dict(nom_pol_state)
    nom_pol.eval()

    prior_pol = BaseBCPolicy(**prior_pol_meta).to(device)
    prior_pol.load_state_dict(prior_pol_state)
    prior_pol.eval()

    actor = LatentActor(
        cfg.world_model.latent_dim,
        int(arch_descs_cpu.shape[1]),
        wm_meta["action_dim"],
        hidden_dim=cfg.world_model.hidden_dim,
        base_policy=prior_pol,
        residual_scale=cfg.qd.residual_scale,
    ).to(device)
    actor.load_state_dict(actor_state)
    actor.eval()

    arch_descs = arch_descs_cpu.to(device)
    arch_u_desc = None if archive_u_desc_cpu is None else archive_u_desc_cpu.to(device)
    ag_cfg = cfg.agent
    delta_std = wm.state_delta_anchor.delta_std if wm.state_delta_anchor is not None else None

    specs: list[tuple[str, Any, DynamicsPerturbation, BehaviorConstraint | None]] = [
        ("nominal_tier1_nominal", _NominalBCWrapper(wm, nom_pol), nominal_pert, None),
        (
            "calibqd_nominal",
            DualProcessAgent(
                actor, wm, calibrator, arch_descs, config=ag_cfg,
                uncertainty_source=uncertainty_source, nominal_policy=nom_pol,
                archive_desc_uncertainty=arch_u_desc, tensor_descriptor_fn=tensor_desc_fn,
            ),
            nominal_pert,
            None,
        ),
        (
            "calibqd_shifted",
            DualProcessAgent(
                actor, wm, calibrator, arch_descs, config=ag_cfg,
                uncertainty_source=uncertainty_source, nominal_policy=nom_pol,
                archive_desc_uncertainty=arch_u_desc, tensor_descriptor_fn=tensor_desc_fn,
            ),
            shifted_pert,
            None,
        ),
        (
            "direct_takeover_shifted",
            DirectTakeoverBaseline(
                actor, wm, calibrator, arch_descs, config=ag_cfg,
                uncertainty_source=uncertainty_source, nominal_policy=nom_pol,
                archive_desc_uncertainty=arch_u_desc, tensor_descriptor_fn=tensor_desc_fn,
            ),
            shifted_pert,
            None,
        ),
        (
            "sp_mppi_s1_shifted",
            AlwaysOnMPCBaseline(
                wm,
                arch_descs[0],
                config=ag_cfg,
                beta_uncertainty=ag_cfg.mppi_beta_uncertainty,
                adapt_residual=False,
                base_policy=nom_pol,
                warmstart_from_base=True,
                replan_stride=1,
                mppi_noise_sigma=ag_cfg.mppi_noise_sigma,
                mppi_action_prior_weight=ag_cfg.mppi_action_prior_weight,
                tensor_descriptor_fn=tensor_desc_fn,
            ),
            shifted_pert,
            None,
        ),
        (
            "sp_mppi_s2_shifted",
            AlwaysOnMPCBaseline(
                wm,
                arch_descs[0],
                config=ag_cfg,
                beta_uncertainty=ag_cfg.mppi_beta_uncertainty,
                adapt_residual=False,
                base_policy=nom_pol,
                warmstart_from_base=True,
                replan_stride=2,
                mppi_noise_sigma=ag_cfg.mppi_noise_sigma,
                mppi_action_prior_weight=ag_cfg.mppi_action_prior_weight,
                tensor_descriptor_fn=tensor_desc_fn,
            ),
            shifted_pert,
            None,
        ),
        (
            "calibqd_coupled_ridge_shifted",
            DualProcessAgent(
                actor,
                wm,
                calibrator,
                arch_descs,
                config=ag_cfg,
                uncertainty_source=uncertainty_source,
                nominal_policy=nom_pol,
                archive_desc_uncertainty=arch_u_desc,
                tensor_descriptor_fn=tensor_desc_fn,
                residual_adapter=CoupledFeatureRidgeAdapter(
                    state_dim=wm.state_dim,
                    action_dim=wm.action_dim,
                    buffer_size=ag_cfg.residual_buffer_size,
                    min_steps=ag_cfg.residual_min_steps,
                    ridge_lambda=ag_cfg.ridge_lambda,
                    delta_std=delta_std,
                    seed=seed,
                ),
            ),
            shifted_pert,
            None,
        ),
        (
            "calibqd_online_sgd_shifted",
            DualProcessAgent(
                actor,
                wm,
                calibrator,
                arch_descs,
                config=ag_cfg,
                uncertainty_source=uncertainty_source,
                nominal_policy=nom_pol,
                archive_desc_uncertainty=arch_u_desc,
                tensor_descriptor_fn=tensor_desc_fn,
                residual_adapter=OnlineSGDDynamicsAdapter(
                    state_dim=wm.state_dim,
                    action_dim=wm.action_dim,
                    buffer_size=ag_cfg.residual_buffer_size,
                    min_steps=ag_cfg.residual_min_steps,
                    ridge_lambda=ag_cfg.ridge_lambda,
                    delta_std=delta_std,
                    seed=seed,
                ),
            ),
            shifted_pert,
            None,
        ),
    ]
    if suite_a_constraint is not None:
        specs.extend(
            [
                (
                    "calibqd_constrained",
                    DualProcessAgent(
                        actor, wm, calibrator, arch_descs, config=ag_cfg,
                        uncertainty_source=uncertainty_source, nominal_policy=nom_pol,
                        archive_desc_uncertainty=arch_u_desc, tensor_descriptor_fn=tensor_desc_fn,
                    ),
                    nominal_pert,
                    suite_a_constraint,
                ),
                (
                    "constrained_sp_mppi_s1",
                    AlwaysOnMPCBaseline(
                        wm,
                        arch_descs[0],
                        config=ag_cfg,
                        beta_uncertainty=ag_cfg.mppi_beta_uncertainty,
                        adapt_residual=False,
                        base_policy=nom_pol,
                        warmstart_from_base=True,
                        replan_stride=1,
                        mppi_noise_sigma=ag_cfg.mppi_noise_sigma,
                        mppi_action_prior_weight=ag_cfg.mppi_action_prior_weight,
                        tensor_descriptor_fn=tensor_desc_fn,
                    ),
                    nominal_pert,
                    suite_a_constraint,
                ),
            ]
        )
    if elites_with_bc_np is not None and descs_with_bc_np is not None:
        specs.append(
            (
                "mpr_matched_shifted",
                MatchedMultiPolicyRouterBaseline(
                    wm,
                    elites_with_bc_np,
                    descs_with_bc_np,
                    policy_spec,
                    calibrator,
                    config=ag_cfg,
                    uncertainty_source=uncertainty_source,
                    base_policy=prior_pol,
                    nominal_policy=nom_pol,
                    archive_desc_uncertainty=arch_u_desc,
                    tensor_descriptor_fn=tensor_desc_fn,
                ),
                shifted_pert,
                None,
            )
        )

    out: dict[str, Any] = {
        "backend": backend_name,
        "device": str(device),
        "cpu_threads": cpu_threads,
        "shifted_condition": shifted_pert.name,
        "constrained_condition": None if suite_a_constraint is None else suite_a_constraint.name,
        "controllers": {},
    }
    for name, agent, pert, c_spec in specs:
        if hasattr(wm, "_eval_graph_cache"):
            wm._eval_graph_cache.clear()
        out["controllers"][name] = _measure_agent_latency(
            env_id,
            agent,
            pert,
            warmup_steps=warmup_steps,
            measured_steps=measured_steps,
            seed=seed * 1000,
            device=device,
            env_kwargs=env_kwargs,
            constraint=c_spec,
        )
    return out


def main() -> None:
    apply_torch_thread_env()
    parser = argparse.ArgumentParser(description="Profile CalibQD GPU + CPU end-to-end latency.")
    parser.add_argument("--config", type=str, default="configs/positive_eval_locked.json")
    parser.add_argument("--task", type=str, default="walker2d", choices=sorted(TASK_DATASETS))
    parser.add_argument("--checkpoint-root", type=str, default="outputs/benchmarks_heldout")
    parser.add_argument("--dataset-cache-dir", type=str, default="outputs/benchmarks_heldout/.dataset_cache")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--uncertainty-source", type=str, default="auto", choices=["auto", "value", "state_delta", "max", "rms"])
    parser.add_argument(
        "--shift-perturbation",
        type=str,
        default=None,
        help="Shift perturbation name to profile (default: knee_locked_0.0x on walker2d, else actuator_0.7x).",
    )
    parser.add_argument("--warmup-steps", type=int, default=120)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--cpu-threads", type=int, nargs="*", default=[1, 4])
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--output", type=str, default="outputs/ablations_heldout/latency_profile.json")
    args = parser.parse_args()

    raw_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = CalibQDConfig.from_json(args.config)
    cfg_seed = replace(cfg, seed=args.seed)
    set_seed(args.seed)
    train_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_ids = raw_cfg.get("datasets", {}).get(args.task, TASK_DATASETS[args.task])
    splits_cfg = raw_cfg.get("splits", {"train_frac": 0.80, "cal_frac": 0.15})
    priors_cfg = raw_cfg.get("training_priors", {})
    episodes, env_id, env_kwargs = load_minari_episodes(
        dataset_ids=ds_ids,
        task=args.task,
        gamma=cfg.world_model.gamma,
        min_episode_length=cfg.world_model.horizon,
        cache_dir=Path(args.dataset_cache_dir),
    )
    desc_fn, _ = get_task_hooks(args.task)
    tensor_desc_fn = get_tensor_descriptor_fn(args.task)
    split = split_episodes(
        episodes,
        train_frac=float(splits_cfg.get("train_frac", 0.80)),
        cal_frac=float(splits_cfg.get("cal_frac", 0.15)),
        seed=args.seed,
    )
    rng_sp = np.random.default_rng(args.seed)
    perm = rng_sp.permutation(len(split.train))
    n_val = max(1, round(float(priors_cfg.get("wm_val_frac", 0.10)) * len(split.train)))
    wm_val_eps = [split.train[int(i)] for i in perm[:n_val]]
    wm_train_eps = [split.train[int(i)] for i in perm[n_val:]]

    ck_dir = Path(args.checkpoint_root) / args.task / f"checkpoints/seed_{args.seed}"
    wm_ckpt = ck_dir / "world_model.pt"
    if not wm_ckpt.is_file():
        raise FileNotFoundError(f"Missing cached world_model checkpoint: {wm_ckpt}")
    action_dim = int(episodes[0].actions.shape[1])
    fps, policy_spec = compute_stage_fingerprints(
        task=args.task,
        dataset_ids=ds_ids,
        cfg_seed=cfg_seed,
        splits_cfg=splits_cfg,
        seed=args.seed,
        action_dim=action_dim,
        uncertainty_source=args.uncertainty_source,
        priors_cfg=priors_cfg,
        wm_train_eps=wm_train_eps,
        descriptor_fn=desc_fn,
    )
    wm = load_world_model_stage(ck_dir, fps["world_model"], train_dev)
    if wm is None:
        raise RuntimeError(
            f"World model checkpoint fingerprint mismatch at {wm_ckpt} (expected {fps['world_model'][:12]})."
        )
    wm.eval()

    # Load locked Stage-3a/3b/4/5 checkpoints directly so latency profiling measures the real locked model.
    cals = load_calibrators_stage(ck_dir, fps["calibrators"])
    if cals is None:
        cals = fit_calibrators(
            wm,
            split.cal,
            cfg_seed,
            np.random.default_rng(args.seed + 3),
            train_dev,
            desc_fn,
            sources=("value", "state_delta", "max", "rms"),
            val_episodes=wm_val_eps,
            use_mc_targets_for_horizon=True,
            tensor_descriptor_fn=tensor_desc_fn,
        )
    w = cfg.world_model.online_window
    val_sl = sample_calibration_slices(
        wm_val_eps,
        horizon=w,
        rng=np.random.default_rng(args.seed + 5),
        device=train_dev,
        descriptor_fn=desc_fn,
        gamma=cfg.world_model.gamma,
    )
    val_td = compute_bootstrapped_td_targets(wm, val_sl, cfg.world_model.gamma)
    if args.uncertainty_source == "auto":
        rhos = {
            s_k: float(
                evaluate_uncertainty_ranking(
                    wm, c_obj, horizon=w, slices=val_sl, gamma=cfg.world_model.gamma, uncertainty_source=s_k, precomputed_td=val_td
                )["spearman_rho"][s_k]
                or -1.0
            )
            for s_k, c_obj in cals.items()
        }
        src = max(rhos, key=lambda k: rhos[k])
    else:
        src = args.uncertainty_source
    cal = cals[src]
    if src != args.uncertainty_source:
        fps, policy_spec = compute_stage_fingerprints(
            task=args.task,
            dataset_ids=ds_ids,
            cfg_seed=cfg_seed,
            splits_cfg=splits_cfg,
            seed=args.seed,
            action_dim=action_dim,
            uncertainty_source=src,
            priors_cfg=priors_cfg,
            wm_train_eps=wm_train_eps,
            descriptor_fn=desc_fn,
        )

    p_res = resolve_training_priors(priors_cfg)
    loaded_p = load_priors_stage(ck_dir, fps["priors"], train_dev)
    if loaded_p is not None:
        bc_pol, prior_pol = loaded_p
    else:
        bc_eps = filter_top_return_episodes(wm_train_eps, top_quantile=float(p_res["nom_bc_top_quantile"]))
        bc_s, bc_a = sample_uniform_state_actions(
            bc_eps, max_samples=int(p_res["nom_bc_max_samples"]), rng=np.random.default_rng(args.seed + 7)
        )
        bc_pol, _ = train_base_bc_policy(
            wm,
            torch.as_tensor(bc_s, dtype=torch.float32, device=train_dev),
            torch.as_tensor(bc_a, dtype=torch.float32, device=train_dev),
            hidden_dim=int(p_res["nom_bc_hidden_dim"]),
            epochs=int(p_res["nom_bc_epochs"]),
            batch_size=int(p_res["nom_bc_batch_size"]),
            seed=args.seed,
            use_raw_state=True,
            cosine_lr=True,
            fit_obs_norm_from_data=True,
        )
        pr_s, pr_a = sample_uniform_state_actions(
            wm_train_eps,
            max_samples=int(p_res["prior_bc_max_samples"]),
            rng=np.random.default_rng(args.seed + 17),
        )
        prior_pol, _ = train_base_bc_policy(
            wm,
            torch.as_tensor(pr_s, dtype=torch.float32, device=train_dev),
            torch.as_tensor(pr_a, dtype=torch.float32, device=train_dev),
            hidden_dim=int(p_res["prior_bc_hidden_dim"]),
            epochs=int(p_res["prior_bc_epochs"]),
            batch_size=int(p_res["prior_bc_batch_size"]),
            seed=args.seed + 1,
            use_raw_state=bool(p_res["prior_use_raw_state"]),
            cosine_lr=True,
            fit_obs_norm_from_data=bool(p_res["prior_use_raw_state"]),
        )
    nom_pol = bc_pol
    if p_res["nominal_policy_type"] == "iql":
        loaded_iql = load_iql_stage(ck_dir, fps["iql"], train_dev)
        if loaded_iql is not None:
            nom_pol = loaded_iql

    arch_loaded = load_archive_stage(ck_dir, fps["archive"])
    qd_starts_n = int(p_res["qd_start_states_count"])
    qd_mid_n = int(p_res["qd_mid_states_count"])
    start_states = torch.as_tensor(
        sample_initial_states(wm_train_eps, count=qd_starts_n, rng=np.random.default_rng(args.seed + 8)),
        dtype=torch.float32,
        device=train_dev,
    )
    mid_states_t = (
        torch.as_tensor(
            sample_mixed_states(
                wm_train_eps, count=qd_mid_n, horizon=cfg.world_model.horizon, rng=np.random.default_rng(args.seed + 9)
            ),
            dtype=torch.float32,
            device=train_dev,
        )
        if bool(p_res["use_mid_states"])
        else None
    )
    u_desc_elites = None
    u_desc_nom = None

    if arch_loaded is not None:
        sols = arch_loaded["solutions"]
        descs = arch_loaded["descriptors"]
        c_bc_np = np.asarray(arch_loaded["bc_descriptor"], dtype=np.float32).reshape(-1)
        policy_spec = arch_loaded["policy_spec"]
        u_desc_elites = arch_loaded.get("desc_uncertainty")
        u_desc_nom = arch_loaded.get("bc_desc_uncertainty")
    else:
        qd_cfg = replace(
            cfg.qd,
            desc_ranges=compute_train_desc_ranges(
                wm_train_eps,
                horizon=cfg.world_model.horizon,
                descriptor_fn=desc_fn,
                rng=np.random.default_rng(args.seed + 19),
            ),
        )
        qd, hist = evolve_repertoire(
            wm,
            cal,
            start_states,
            policy_spec,
            tensor_desc_fn,
            qd_cfg,
            cfg.world_model.horizon,
            seed=args.seed,
            uncertainty_source=src,
            require_state_anchor=True,
            base_policy=prior_pol,
            nominal_policy=nom_pol,
            mid_states=mid_states_t,
        )
        sols, descs, objs = qd.elites()
        if sols.shape[0] > 0:
            order = np.argsort(objs)[::-1]
            sols, descs = sols[order], descs[order]
        c_bc = hist.get("bc_descriptor")
        if c_bc is None:
            c_bc = compute_bc_descriptor(
                wm, cal, start_states, policy_spec, tensor_desc_fn, cfg.world_model.horizon, src, nom_pol, mid_states=mid_states_t
            )
        c_bc_np = np.asarray(c_bc, dtype=np.float32).reshape(-1)
    if u_desc_nom is None:
        b_nom_u, u_nom_2d = compute_elite_descriptor_uncertainty(
            wm, cal, np.zeros((1, policy_spec.param_dim), dtype=np.float64),
            start_states, policy_spec, cfg.world_model.horizon, tensor_desc_fn,
            uncertainty_source=src, base_policy=nom_pol, mid_states=mid_states_t,
        )
        u_desc_nom = (u_nom_2d[0] + np.maximum(b_nom_u[0] - c_bc_np.astype(np.float64), 0.0)).astype(np.float32)
    if u_desc_elites is None:
        if sols.shape[0] > 0:
            b_el_u, u_el_raw = compute_elite_descriptor_uncertainty(
                wm, cal, sols, start_states, policy_spec, cfg.world_model.horizon, tensor_desc_fn,
                uncertainty_source=src, base_policy=prior_pol, mid_states=mid_states_t,
            )
            u_desc_elites = u_el_raw + np.maximum(b_el_u - np.asarray(descs, dtype=np.float64), 0.0)
        else:
            u_desc_elites = np.zeros((0, int(c_bc_np.shape[0])), dtype=np.float64)
    archive_u_desc_cpu = torch.as_tensor(
        np.concatenate([np.asarray(u_desc_nom, dtype=np.float32)[None, :], np.asarray(u_desc_elites, dtype=np.float32)], axis=0)
        if sols.shape[0] > 0
        else np.asarray(u_desc_nom, dtype=np.float32)[None, :],
        dtype=torch.float32,
    )

    c_bc_t = torch.as_tensor(c_bc_np, dtype=torch.float32, device=train_dev)
    zero_param = np.zeros(policy_spec.param_dim, dtype=np.float32)
    elites_with_bc_np = (
        np.concatenate([zero_param[None, :], np.asarray(sols, dtype=np.float32)], axis=0)
        if sols.shape[0] > 0
        else None
    )
    descs_with_bc_np = (
        np.concatenate([c_bc_np[None, :], np.asarray(descs, dtype=np.float32)], axis=0)
        if sols.shape[0] > 0
        else None
    )

    actor_loaded = load_actor_stage(ck_dir, fps["actor"], train_dev, base_policy=prior_pol)
    if actor_loaded is not None:
        actor, arch_descs_t = actor_loaded
        arch_descs_cpu = arch_descs_t.detach().cpu()
    else:
        actor = LatentActor(
            cfg.world_model.latent_dim,
            int(c_bc_t.shape[0]),
            int(episodes[0].actions.shape[1]),
            hidden_dim=cfg.world_model.hidden_dim,
            base_policy=prior_pol,
            residual_scale=cfg.qd.residual_scale,
        ).to(train_dev)
        if sols.shape[0] > 0:
            distill_s = torch.as_tensor(
                sample_uniform_states(wm_train_eps, max_states=20_000, rng=np.random.default_rng(args.seed + 6)),
                dtype=torch.float32,
                device=train_dev,
            )
            distill_archive(
                actor, wm, sols, descs, distill_s, policy_spec, cfg.train,
                seed=args.seed, base_policy=prior_pol,
            )
            arch_descs_cpu = torch.cat([c_bc_t.unsqueeze(0), torch.as_tensor(descs, dtype=torch.float32, device=train_dev)], dim=0).cpu()
        else:
            arch_descs_cpu = c_bc_t.unsqueeze(0).cpu()
    actor.eval()

    perts = get_task_perturbations(args.task, "full")
    nominal_pert = next(p for p in perts if p.name == "nominal")
    shift_name = args.shift_perturbation or ("knee_locked_0.0x" if args.task == "walker2d" else "actuator_0.7x")
    matched_perts = [p for p in perts if p.name == shift_name]
    if not matched_perts:
        raise ValueError(
            f"Unknown --shift-perturbation {shift_name!r} for task {args.task!r}; available: {[p.name for p in perts]}"
        )
    shifted_pert = matched_perts[0]
    task_constraints = get_task_constraints(args.task)
    suite_a_constraint = task_constraints[0] if task_constraints else None

    wm_state = {k: v.detach().cpu() for k, v in wm.state_dict().items()}
    wm_meta = {
        "state_dim": wm.state_dim,
        "action_dim": wm.action_dim,
        "desc_dim": wm.desc_dim,
        "aux_dim": wm.aux_dim,
    }
    actor_state = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
    nom_pol_state = {k: v.detach().cpu() for k, v in nom_pol.state_dict().items()}
    nom_pol_meta = {
        "latent_dim": nom_pol.latent_dim,
        "action_dim": nom_pol.action_dim,
        "hidden_dim": int(nom_pol.net[0].out_features),
        "action_scale": nom_pol.action_scale,
        "state_dim": nom_pol.state_dim,
    }
    prior_pol_state = {k: v.detach().cpu() for k, v in prior_pol.state_dict().items()}
    prior_pol_meta = {
        "latent_dim": prior_pol.latent_dim,
        "action_dim": prior_pol.action_dim,
        "hidden_dim": int(prior_pol.net[0].out_features),
        "action_scale": prior_pol.action_scale,
        "state_dim": prior_pol.state_dim,
    }

    report: dict[str, Any] = {
        "task": args.task,
        "seed": args.seed,
        "config": args.config,
        "num_niches": int(arch_descs_cpu.shape[0]),
        "warmup_steps": args.warmup_steps,
        "measured_steps": args.steps,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "backends": {},
    }

    if torch.cuda.is_available() and not args.skip_gpu:
        res_gpu = _profile_backend(
            "gpu_cuda_graphs",
            torch.device("cuda"),
            env_id=env_id,
            env_kwargs=env_kwargs,
            wm_state=wm_state,
            wm_meta=wm_meta,
            actor_state=actor_state,
            nom_pol_state=nom_pol_state,
            nom_pol_meta=nom_pol_meta,
            prior_pol_state=prior_pol_state,
            prior_pol_meta=prior_pol_meta,
            calibrator=cal,
            arch_descs_cpu=arch_descs_cpu,
            archive_u_desc_cpu=archive_u_desc_cpu,
            tensor_desc_fn=tensor_desc_fn,
            elites_with_bc_np=elites_with_bc_np,
            descs_with_bc_np=descs_with_bc_np,
            policy_spec=policy_spec,
            cfg=cfg,
            uncertainty_source=src,
            nominal_pert=nominal_pert,
            shifted_pert=shifted_pert,
            suite_a_constraint=suite_a_constraint,
            warmup_steps=args.warmup_steps,
            measured_steps=args.steps,
            seed=args.seed,
        )
        report["backends"]["gpu_cuda_graphs"] = res_gpu

    for n_thr in args.cpu_threads:
        b_name = f"cpu_{n_thr}t"
        res_cpu = _profile_backend(
            b_name,
            torch.device("cpu"),
            env_id=env_id,
            env_kwargs=env_kwargs,
            wm_state=wm_state,
            wm_meta=wm_meta,
            actor_state=actor_state,
            nom_pol_state=nom_pol_state,
            nom_pol_meta=nom_pol_meta,
            prior_pol_state=prior_pol_state,
            prior_pol_meta=prior_pol_meta,
            calibrator=cal,
            arch_descs_cpu=arch_descs_cpu,
            archive_u_desc_cpu=archive_u_desc_cpu,
            tensor_desc_fn=tensor_desc_fn,
            elites_with_bc_np=elites_with_bc_np,
            descs_with_bc_np=descs_with_bc_np,
            policy_spec=policy_spec,
            cfg=cfg,
            uncertainty_source=src,
            nominal_pert=nominal_pert,
            shifted_pert=shifted_pert,
            suite_a_constraint=suite_a_constraint,
            warmup_steps=args.warmup_steps,
            measured_steps=args.steps,
            seed=args.seed,
            cpu_threads=int(n_thr),
        )
        report["backends"][b_name] = res_cpu

    out_path = Path(args.output)
    _atomic_write_json(out_path, report, sanitize=True)
    print(f"Saved latency profile to {out_path}")
    for b_name, b_data in report["backends"].items():
        print(f"\n=== {b_name} ({b_data['shifted_condition']}) ===")
        for c_name, st in b_data["controllers"].items():
            print(
                f"  {c_name:26s} | mean={st['mean_step_ms']:6.2f}ms (a={st['mean_act_ms']:5.2f}+o={st['mean_observe_ms']:5.2f}) | "
                f"p50={st['p50_step_ms']:6.2f} p95={st['p95_step_ms']:6.2f} p99={st['p99_step_ms']:6.2f} | "
                f"p95_Hz={st['max_hz_p95']:6.1f} | s2={st['s2_rate']*100:5.1f}%"
            )
            if c_name.endswith("_shifted") and not c_name.startswith("sp_mppi") and not st.get("shift_triggered", False):
                print(
                    f"  WARNING: {b_name}/{c_name} recorded 0 shift activations (s2_steps + sw_steps == 0) "
                    f"under {b_data['shifted_condition']!r}!"
                )


if __name__ == "__main__":
    main()
