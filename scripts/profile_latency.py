"""Profile warmed end-to-end controller latency (act + observe) on GPU and CPU edge budgets."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from calibqd.agent import CoupledFeatureRidgeAdapter, DualProcessAgent
from calibqd.baselines import (
    AlwaysOnMPCBaseline,
    DirectTakeoverBaseline,
    MatchedMultiPolicyRouterBaseline,
    OnlineSGDDynamicsAdapter,
)
from calibqd.checkpoints import (
    load_actor_stage,
    load_archive_stage,
    load_calibrators_stage,
    load_priors_stage,
    load_world_model_stage,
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
    sample_uniform_state_actions,
    sample_uniform_states,
    split_episodes,
)
from calibqd.environments import (
    DynamicsPerturbation,
    flatten_observation,
    get_task_perturbations,
    make_perturbed_env,
)
from calibqd.metrics import (
    compute_bootstrapped_td_targets,
    evaluate_uncertainty_ranking,
    fit_calibrators,
)
from calibqd.policy import LatentActor, distill_archive, train_base_bc_policy
from calibqd.qd import PolicySpec, compute_bc_descriptor, evolve_repertoire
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
) -> dict[str, float]:
    env = make_perturbed_env(env_id, perturbation, env_kwargs=env_kwargs)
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
            done = False
            while not done and warm_done < warmup_steps:
                s_t = torch.as_tensor(flatten_observation(obs), dtype=torch.float32, device=device)
                if warm_done == 0 and device.type == "cuda" and hasattr(agent, "_evaluate_niches"):
                    # Capture Tier-2 and Tier-3 CUDA graphs during warmup so cold capture never leaks into timings.
                    try:
                        agent._evaluate_niches(s_t)
                        if hasattr(agent, "plan_mppi") and hasattr(agent, "archive_descriptors"):
                            agent.plan_mppi(s_t, agent.archive_descriptors[0].to(device=device))
                        if hasattr(agent, "reset_episode"):
                            agent.reset_episode()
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
            done = False
            while not done and total_measured < measured_steps:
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
    elites_with_bc_np: np.ndarray | None,
    descs_with_bc_np: np.ndarray | None,
    policy_spec: PolicySpec,
    cfg: CalibQDConfig,
    uncertainty_source: str,
    nominal_pert: DynamicsPerturbation,
    shifted_pert: DynamicsPerturbation,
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
    ag_cfg = cfg.agent
    delta_std = wm.state_delta_anchor.delta_std if wm.state_delta_anchor is not None else None

    specs: list[tuple[str, Any, DynamicsPerturbation]] = [
        ("nominal_bc_nominal", _NominalBCWrapper(wm, nom_pol), nominal_pert),
        (
            "calibqd_nominal",
            DualProcessAgent(
                actor, wm, calibrator, arch_descs, config=ag_cfg,
                uncertainty_source=uncertainty_source, nominal_policy=nom_pol,
            ),
            nominal_pert,
        ),
        (
            "calibqd_shifted",
            DualProcessAgent(
                actor, wm, calibrator, arch_descs, config=ag_cfg,
                uncertainty_source=uncertainty_source, nominal_policy=nom_pol,
            ),
            shifted_pert,
        ),
        (
            "direct_takeover_shifted",
            DirectTakeoverBaseline(
                actor, wm, calibrator, arch_descs, config=ag_cfg,
                uncertainty_source=uncertainty_source, nominal_policy=nom_pol,
            ),
            shifted_pert,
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
            ),
            shifted_pert,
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
            ),
            shifted_pert,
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
        ),
    ]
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
                ),
                shifted_pert,
            )
        )

    out: dict[str, Any] = {
        "backend": backend_name,
        "device": str(device),
        "cpu_threads": cpu_threads,
        "shifted_condition": shifted_pert.name,
        "controllers": {},
    }
    for name, agent, pert in specs:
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
        )
    return out


def _apply_torch_thread_env() -> None:
    """Honor TORCH_NUM_THREADS and TORCH_NUM_INTEROP_THREADS when exported by shell launchers."""
    raw_intra = os.environ.get("TORCH_NUM_THREADS")
    if raw_intra:
        n_intra = int(raw_intra)
        if n_intra >= 1:
            torch.set_num_threads(n_intra)
    raw_interop = os.environ.get("TORCH_NUM_INTEROP_THREADS")
    if raw_interop:
        n_interop = int(raw_interop)
        if n_interop >= 1:
            with contextlib.suppress(RuntimeError):
                torch.set_num_interop_threads(n_interop)


def main() -> None:
    _apply_torch_thread_env()
    parser = argparse.ArgumentParser(description="Profile CalibQD GPU + CPU end-to-end latency.")
    parser.add_argument("--config", type=str, default="configs/positive_eval_locked.json")
    parser.add_argument("--task", type=str, default="walker2d", choices=sorted(TASK_DATASETS))
    parser.add_argument("--checkpoint-root", type=str, default="outputs/benchmarks_heldout")
    parser.add_argument("--dataset-cache-dir", type=str, default="outputs/benchmarks_heldout/.dataset_cache")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--uncertainty-source", type=str, default="auto", choices=["auto", "value", "state_delta", "max", "rms"])
    parser.add_argument("--warmup-steps", type=int, default=120)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--cpu-threads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--output", type=str, default="outputs/ablations_heldout/latency_profile.json")
    args = parser.parse_args()

    raw_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = CalibQDConfig.from_json(args.config)
    set_seed(args.seed)
    train_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_ids = raw_cfg.get("datasets", {}).get(args.task, TASK_DATASETS[args.task])
    splits_cfg = raw_cfg.get("splits", {"train_frac": 0.80, "cal_frac": 0.15})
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
    n_val = max(1, round(float(raw_cfg.get("training_priors", {}).get("wm_val_frac", 0.10)) * len(split.train)))
    wm_val_eps = [split.train[int(i)] for i in perm[:n_val]]
    wm_train_eps = [split.train[int(i)] for i in perm[n_val:]]

    ck_dir = Path(args.checkpoint_root) / args.task / f"checkpoints/seed_{args.seed}"
    wm_ckpt = ck_dir / "world_model.pt"
    if not wm_ckpt.is_file():
        raise FileNotFoundError(f"Missing cached world_model checkpoint: {wm_ckpt}")
    wm_fp = torch.load(wm_ckpt, map_location=train_dev, weights_only=False)["fingerprint"]
    wm = load_world_model_stage(ck_dir, wm_fp, train_dev)
    assert wm is not None
    wm.eval()

    # Load locked Stage-3a/3b/4/5 checkpoints directly so latency profiling measures the real locked model.
    cals = None
    cal_file = ck_dir / "calibrators.json"
    if cal_file.is_file():
        try:
            cal_meta = json.loads(cal_file.read_text(encoding="utf-8"))
            if isinstance(cal_meta, dict) and "fingerprint" in cal_meta:
                cals = load_calibrators_stage(ck_dir, str(cal_meta["fingerprint"]))
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            cals = None
    if cals is None:
        cals = fit_calibrators(
            wm,
            split.cal,
            cfg,
            np.random.default_rng(args.seed + 3),
            train_dev,
            desc_fn,
            sources=("value", "state_delta", "max", "rms"),
            val_episodes=wm_val_eps,
            use_mc_targets_for_horizon=True,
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

    nom_pol = None
    prior_pol = None
    priors_file = ck_dir / "priors.pt"
    if priors_file.is_file():
        try:
            p_raw = torch.load(priors_file, map_location=train_dev, weights_only=True)
            if isinstance(p_raw, dict) and "fingerprint" in p_raw:
                loaded_p = load_priors_stage(ck_dir, str(p_raw["fingerprint"]), train_dev)
                if loaded_p is not None:
                    nom_pol, prior_pol = loaded_p
        except (OSError, RuntimeError, KeyError, TypeError, ValueError):
            nom_pol = prior_pol = None
    if nom_pol is None or prior_pol is None:
        priors_cfg = raw_cfg.get("training_priors", {})
        bc_eps = filter_top_return_episodes(wm_train_eps, top_quantile=float(priors_cfg.get("nom_bc_top_quantile", 0.20)))
        bc_s, bc_a = sample_uniform_state_actions(
            bc_eps, max_samples=int(priors_cfg.get("nom_bc_max_samples", 200_000)), rng=np.random.default_rng(args.seed + 7)
        )
        nom_pol, _ = train_base_bc_policy(
            wm,
            torch.as_tensor(bc_s, dtype=torch.float32, device=train_dev),
            torch.as_tensor(bc_a, dtype=torch.float32, device=train_dev),
            hidden_dim=int(priors_cfg.get("nom_bc_hidden_dim", 256)),
            epochs=int(priors_cfg.get("nom_bc_epochs", 60)),
            batch_size=int(priors_cfg.get("nom_bc_batch_size", 512)),
            seed=args.seed,
            use_raw_state=True,
            cosine_lr=True,
            fit_obs_norm_from_data=True,
        )
        pr_s, pr_a = sample_uniform_state_actions(
            wm_train_eps,
            max_samples=int(priors_cfg.get("prior_bc_max_samples", 120_000)),
            rng=np.random.default_rng(args.seed + 17),
        )
        prior_pol, _ = train_base_bc_policy(
            wm,
            torch.as_tensor(pr_s, dtype=torch.float32, device=train_dev),
            torch.as_tensor(pr_a, dtype=torch.float32, device=train_dev),
            hidden_dim=int(priors_cfg.get("prior_bc_hidden_dim", 256)),
            epochs=int(priors_cfg.get("prior_bc_epochs", 40)),
            batch_size=int(priors_cfg.get("prior_bc_batch_size", 512)),
            seed=args.seed + 1,
            use_raw_state=bool(priors_cfg.get("prior_use_raw_state", True)),
            cosine_lr=True,
            fit_obs_norm_from_data=bool(priors_cfg.get("prior_use_raw_state", True)),
        )

    arch_loaded = None
    arch_meta_file = ck_dir / "archive_meta.json"
    if arch_meta_file.is_file():
        try:
            a_meta = json.loads(arch_meta_file.read_text(encoding="utf-8"))
            if isinstance(a_meta, dict) and "fingerprint" in a_meta:
                arch_loaded = load_archive_stage(ck_dir, str(a_meta["fingerprint"]))
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            arch_loaded = None

    if arch_loaded is not None:
        sols = arch_loaded["solutions"]
        descs = arch_loaded["descriptors"]
        c_bc_np = np.asarray(arch_loaded["bc_descriptor"], dtype=np.float32).reshape(-1)
        policy_spec = arch_loaded["policy_spec"]
    else:
        qd_cfg = replace(cfg.qd, desc_ranges=compute_train_desc_ranges(wm_train_eps))
        policy_spec = PolicySpec(
            cfg.world_model.latent_dim,
            8,
            int(episodes[0].actions.shape[1]),
            action_scale=1.0,
            residual_scale=qd_cfg.residual_scale,
        )
        start_states = torch.as_tensor(
            sample_initial_states(wm_train_eps, count=16, rng=np.random.default_rng(args.seed + 8)),
            dtype=torch.float32,
            device=train_dev,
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
        )
        sols, descs, objs = qd.elites()
        if sols.shape[0] > 0:
            order = np.argsort(objs)[::-1]
            sols, descs = sols[order], descs[order]
        c_bc = hist.get("bc_descriptor")
        if c_bc is None:
            c_bc = compute_bc_descriptor(wm, cal, start_states, policy_spec, tensor_desc_fn, cfg.world_model.horizon, src, nom_pol)
        c_bc_np = np.asarray(c_bc, dtype=np.float32).reshape(-1)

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

    actor_loaded = None
    actor_file = ck_dir / "actor.pt"
    if actor_file.is_file():
        try:
            act_raw = torch.load(actor_file, map_location=train_dev, weights_only=True)
            if isinstance(act_raw, dict) and "fingerprint" in act_raw:
                actor_loaded = load_actor_stage(ck_dir, str(act_raw["fingerprint"]), train_dev, base_policy=prior_pol)
        except (OSError, RuntimeError, KeyError, TypeError, ValueError):
            actor_loaded = None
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

    perts = get_task_perturbations(args.task, "all")
    nominal_pert = next(p for p in perts if p.name == "nominal")
    shifted_pert = next((p for p in perts if p.name == "actuator_0.7x"), perts[1])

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
            elites_with_bc_np=elites_with_bc_np,
            descs_with_bc_np=descs_with_bc_np,
            policy_spec=policy_spec,
            cfg=cfg,
            uncertainty_source=src,
            nominal_pert=nominal_pert,
            shifted_pert=shifted_pert,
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
            elites_with_bc_np=elites_with_bc_np,
            descs_with_bc_np=descs_with_bc_np,
            policy_spec=policy_spec,
            cfg=cfg,
            uncertainty_source=src,
            nominal_pert=nominal_pert,
            shifted_pert=shifted_pert,
            warmup_steps=args.warmup_steps,
            measured_steps=args.steps,
            seed=args.seed,
            cpu_threads=int(n_thr),
        )
        report["backends"][b_name] = res_cpu

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved latency profile to {out_path}")
    for b_name, b_data in report["backends"].items():
        print(f"\n=== {b_name} ({b_data['shifted_condition']}) ===")
        for c_name, st in b_data["controllers"].items():
            print(
                f"  {c_name:26s} | mean={st['mean_step_ms']:6.2f}ms (a={st['mean_act_ms']:5.2f}+o={st['mean_observe_ms']:5.2f}) | "
                f"p50={st['p50_step_ms']:6.2f} p95={st['p95_step_ms']:6.2f} p99={st['p99_step_ms']:6.2f} | "
                f"p95_Hz={st['max_hz_p95']:6.1f} | s2={st['s2_rate']*100:5.1f}%"
            )


if __name__ == "__main__":
    main()
