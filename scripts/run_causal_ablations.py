"""Run causal ablations, offline QD calibration checks, and leak-free calibration verification."""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from calibqd._runtime import apply_torch_thread_env
from calibqd.adapters import CoupledFeatureRidgeAdapter, OnlineSGDDynamicsAdapter
from calibqd.agent import DualProcessAgent
from calibqd.baselines import (
    DirectTakeoverBaseline,
    MatchedMultiPolicyRouterBaseline,
    SingleElitePolicyAgent,
)
from calibqd.checkpoints import (
    _atomic_write_json,
    compute_stage_fingerprints,
    load_actor_stage,
    load_archive_stage,
    load_calibrators_stage,
    load_iql_stage,
    load_priors_stage,
    load_td3bc_stage,
    load_world_model_stage,
    resolve_training_priors,
    save_td3bc_stage,
)
from calibqd.config import CalibQDConfig
from calibqd.datasets import (
    compute_train_desc_ranges,
    filter_top_return_episodes,
    get_task_hooks,
    get_tensor_descriptor_fn,
    load_minari_episodes,
    measure_descriptor_coverage,
    sample_calibration_slices,
    sample_initial_states,
    sample_mixed_states,
    sample_return_weighted_state_actions,
    sample_uniform_state_actions,
    sample_uniform_states,
    sample_uniform_transitions,
    split_episodes,
)
from calibqd.environments import (
    STANDARD_PERTURBATIONS,
    evaluate_agent_in_env,
    get_task_constraints,
    get_task_perturbations,
)
from calibqd.metrics import (
    compute_bootstrapped_td_targets,
    evaluate_uncertainty_ranking,
    fit_calibrators,
    paired_permutation_pvalue,
)
from calibqd.policy import LatentActor, distill_archive, train_base_bc_policy, train_td3bc_policy
from calibqd.qd import compute_bc_descriptor, compute_elite_descriptor_uncertainty, evolve_repertoire
from calibqd.world_model import set_seed

DEFAULT_DATASETS: dict[str, list[str]] = {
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


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * float(p_values[idx]))
        adjusted[idx] = min(1.0, running)
    return adjusted


def _benjamini_hochberg(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 1.0
    for rev_rank, idx in enumerate(reversed(order)):
        rank = m - rev_rank
        running = min(running, float(p_values[idx]) * m / rank)
        adjusted[idx] = min(1.0, running)
    return adjusted


def _mean_sd(vals: list[float]) -> dict[str, float | int]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)) if arr.size else 0.0,
        "sd": float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0,
    }


def _build_seed_bundle(
    task: str,
    seed: int,
    cfg: CalibQDConfig,
    raw_cfg: dict[str, Any],
    *,
    checkpoint_root: Path,
    dataset_cache_dir: Path,
    device: torch.device,
    uncertainty_source: str = "auto",
) -> dict[str, Any]:
    set_seed(seed)
    cfg_s = replace(cfg, seed=seed)
    ds_ids = raw_cfg.get("datasets", {}).get(task, DEFAULT_DATASETS[task])
    splits_cfg = raw_cfg.get("splits", {"train_frac": 0.80, "cal_frac": 0.15})
    priors_cfg = raw_cfg.get("training_priors", {})

    episodes, env_id, env_kwargs = load_minari_episodes(
        dataset_ids=ds_ids,
        task=task,
        gamma=cfg_s.world_model.gamma,
        min_episode_length=cfg_s.world_model.horizon,
        cache_dir=dataset_cache_dir,
    )
    desc_fn, _ = get_task_hooks(task)
    tensor_desc_fn = get_tensor_descriptor_fn(task)
    split = split_episodes(
        episodes,
        train_frac=float(splits_cfg.get("train_frac", 0.80)),
        cal_frac=float(splits_cfg.get("cal_frac", 0.15)),
        seed=seed,
    )
    rng_sp = np.random.default_rng(seed)
    n_val = max(1, round(float(priors_cfg.get("wm_val_frac", 0.10)) * len(split.train)))
    perm = rng_sp.permutation(len(split.train))
    wm_val_eps = [split.train[int(i)] for i in perm[:n_val]]
    wm_train_eps = [split.train[int(i)] for i in perm[n_val:]]

    ck_dir = checkpoint_root / task / f"checkpoints/seed_{seed}"
    wm_ckpt = ck_dir / "world_model.pt"
    if not wm_ckpt.is_file():
        raise FileNotFoundError(f"Missing cached world_model checkpoint: {wm_ckpt}")
    action_dim = int(episodes[0].actions.shape[1])
    fps, policy_spec = compute_stage_fingerprints(
        task=task,
        dataset_ids=ds_ids,
        cfg_seed=cfg_s,
        splits_cfg=splits_cfg,
        seed=seed,
        action_dim=action_dim,
        uncertainty_source=uncertainty_source,
        priors_cfg=priors_cfg,
        wm_train_eps=wm_train_eps,
        descriptor_fn=desc_fn,
    )
    wm = load_world_model_stage(ck_dir, fps["world_model"], device)
    if wm is None:
        raise RuntimeError(
            f"World model checkpoint fingerprint mismatch at {wm_ckpt} (expected {fps['world_model'][:12]})."
        )
    wm.eval()

    w = cfg_s.world_model.online_window
    h = cfg_s.world_model.horizon
    gamma = cfg_s.world_model.gamma

    # Load locked stage calibrators if available to guarantee zero drift vs run_benchmark.py.
    cals = load_calibrators_stage(ck_dir, fps["calibrators"])
    if cals is None:
        cals = fit_calibrators(
            wm,
            split.cal,
            cfg_s,
            np.random.default_rng(seed + 3),
            device,
            desc_fn,
            sources=("value", "state_delta", "max", "rms"),
            val_episodes=wm_val_eps,
            use_mc_targets_for_horizon=True,
            tensor_descriptor_fn=tensor_desc_fn,
        )
    val_sl = sample_calibration_slices(
        wm_val_eps, horizon=w, rng=np.random.default_rng(seed + 5), device=device, descriptor_fn=desc_fn, gamma=gamma
    )
    val_td = compute_bootstrapped_td_targets(wm, val_sl, gamma)
    if uncertainty_source == "auto":
        rhos = {
            src: float(
                evaluate_uncertainty_ranking(
                    wm, c_obj, horizon=w, slices=val_sl, gamma=gamma, uncertainty_source=src, precomputed_td=val_td
                )["spearman_rho"][src]
                or -1.0
            )
            for src, c_obj in cals.items()
        }
        src_resolved = max(rhos, key=lambda k: rhos[k])
    else:
        src_resolved = uncertainty_source
    cal = cals[src_resolved]
    if src_resolved != uncertainty_source:
        fps, policy_spec = compute_stage_fingerprints(
            task=task,
            dataset_ids=ds_ids,
            cfg_seed=cfg_s,
            splits_cfg=splits_cfg,
            seed=seed,
            action_dim=action_dim,
            uncertainty_source=src_resolved,
            priors_cfg=priors_cfg,
            wm_train_eps=wm_train_eps,
            descriptor_fn=desc_fn,
        )

    # Load locked Stage-3b priors (and IQL Tier-1 policy when configured).
    p_res = resolve_training_priors(priors_cfg)
    loaded_p = load_priors_stage(ck_dir, fps["priors"], device)
    if loaded_p is not None:
        bc_pol, prior_pol = loaded_p
    else:
        nom_top_q = float(p_res["nom_bc_top_quantile"])
        nom_max_samples = int(p_res["nom_bc_max_samples"])
        nom_epochs = int(p_res["nom_bc_epochs"])
        nom_hidden = int(p_res["nom_bc_hidden_dim"])
        prior_max_samples = int(p_res["prior_bc_max_samples"])
        prior_epochs = int(p_res["prior_bc_epochs"])
        prior_hidden = int(p_res["prior_bc_hidden_dim"])
        prior_beta = float(p_res["prior_return_weighted_beta"])
        cond_cov = float(p_res["conditional_decouple_coverage"])
        prior_use_raw = bool(p_res["prior_use_raw_state"])

        bc_eps = filter_top_return_episodes(wm_train_eps, top_quantile=nom_top_q)
        bc_s, bc_a = sample_uniform_state_actions(bc_eps, max_samples=nom_max_samples, rng=np.random.default_rng(seed + 7))
        bc_pol, _ = train_base_bc_policy(
            wm,
            torch.as_tensor(bc_s, dtype=torch.float32, device=device),
            torch.as_tensor(bc_a, dtype=torch.float32, device=device),
            hidden_dim=nom_hidden,
            epochs=nom_epochs,
            batch_size=512,
            seed=seed,
            use_raw_state=True,
            cosine_lr=True,
            fit_obs_norm_from_data=True,
        )

        prior_eps = wm_train_eps
        if cond_cov < 1.0 and measure_descriptor_coverage(bc_eps, wm_train_eps) >= cond_cov:
            prior_eps = filter_top_return_episodes(wm_train_eps, top_quantile=0.50)
        if prior_beta > 0.0:
            pr_s, pr_a, pr_w = sample_return_weighted_state_actions(
                prior_eps, max_samples=prior_max_samples, rng=np.random.default_rng(seed + 17), beta=prior_beta
            )
        else:
            pr_s, pr_a = sample_uniform_state_actions(
                prior_eps, max_samples=prior_max_samples, rng=np.random.default_rng(seed + 17)
            )
            pr_w = None
        prior_pol, _ = train_base_bc_policy(
            wm,
            torch.as_tensor(pr_s, dtype=torch.float32, device=device),
            torch.as_tensor(pr_a, dtype=torch.float32, device=device),
            hidden_dim=prior_hidden,
            epochs=prior_epochs,
            batch_size=512,
            seed=seed + 1,
            sample_weights=pr_w,
            use_raw_state=prior_use_raw,
            cosine_lr=True,
            fit_obs_norm_from_data=prior_use_raw,
        )
    nom_pol = bc_pol
    if p_res["nominal_policy_type"] == "iql":
        loaded_iql = load_iql_stage(ck_dir, fps["iql"], device)
        if loaded_iql is not None:
            nom_pol = loaded_iql

    # Load locked Stage-4 archive checkpoint when available.
    qd_starts = int(priors_cfg.get("qd_start_states_count", 16))
    qd_use_mid = bool(priors_cfg.get("use_mid_states", False))
    qd_mid_count = int(priors_cfg.get("qd_mid_states_count", qd_starts))
    horizon_matched_ranges = bool(priors_cfg.get("horizon_matched_desc_ranges", False))
    qd_cfg = cfg_s.qd
    if qd_cfg.auto_desc_ranges:
        if horizon_matched_ranges:
            qd_cfg = replace(
                qd_cfg,
                desc_ranges=compute_train_desc_ranges(
                    wm_train_eps, horizon=h, descriptor_fn=desc_fn, rng=np.random.default_rng(seed + 19)
                ),
            )
        else:
            qd_cfg = replace(qd_cfg, desc_ranges=compute_train_desc_ranges(wm_train_eps))

    arch_loaded = load_archive_stage(ck_dir, fps["archive"])
    u_desc_elites = None
    u_desc_nom = None
    start_states = torch.as_tensor(
        sample_initial_states(wm_train_eps, count=qd_starts, rng=np.random.default_rng(seed + 8)),
        dtype=torch.float32,
        device=device,
    )
    mid_states_t = (
        torch.as_tensor(
            sample_mixed_states(wm_train_eps, count=qd_mid_count, horizon=h, rng=np.random.default_rng(seed + 9)),
            dtype=torch.float32,
            device=device,
        )
        if qd_use_mid
        else None
    )

    if arch_loaded is not None:
        sols = arch_loaded["solutions"]
        descs = arch_loaded["descriptors"]
        objs = arch_loaded["objectives"]
        c_bc_np = np.asarray(arch_loaded["bc_descriptor"], dtype=np.float32).reshape(-1)
        policy_spec = arch_loaded["policy_spec"]
        u_desc_elites = arch_loaded.get("desc_uncertainty")
        u_desc_nom = arch_loaded.get("bc_desc_uncertainty")
    else:
        qd, hist = evolve_repertoire(
            wm,
            cal,
            start_states,
            policy_spec,
            tensor_desc_fn,
            qd_cfg,
            h,
            seed=seed,
            uncertainty_source=src_resolved,
            require_state_anchor=True,
            base_policy=prior_pol,
            nominal_policy=nom_pol,
            mid_states=mid_states_t,
        )
        sols, descs, objs = qd.elites()
        if sols.shape[0] > 0:
            order = np.argsort(objs)[::-1]
            sols, descs, objs = sols[order], descs[order], objs[order]
        c_bc = hist.get("bc_descriptor")
        if c_bc is None:
            c_bc = compute_bc_descriptor(
                wm, cal, start_states, policy_spec, tensor_desc_fn, h, src_resolved, nom_pol, mid_states=mid_states_t
            )
        c_bc_np = np.asarray(c_bc, dtype=np.float32).reshape(-1)
    if u_desc_nom is None:
        b_nom_u, u_nom_2d = compute_elite_descriptor_uncertainty(
            wm, cal, np.zeros((1, policy_spec.param_dim), dtype=np.float64),
            start_states, policy_spec, h, tensor_desc_fn,
            uncertainty_source=src_resolved, base_policy=nom_pol, mid_states=mid_states_t,
        )
        u_desc_nom = (u_nom_2d[0] + np.maximum(b_nom_u[0] - c_bc_np.astype(np.float64), 0.0)).astype(np.float32)
    if u_desc_elites is None:
        if sols.shape[0] > 0:
            b_el_u, u_el_raw = compute_elite_descriptor_uncertainty(
                wm, cal, sols, start_states, policy_spec, h, tensor_desc_fn,
                uncertainty_source=src_resolved, base_policy=prior_pol, mid_states=mid_states_t,
            )
            u_desc_elites = u_el_raw + np.maximum(b_el_u - np.asarray(descs, dtype=np.float64), 0.0)
        else:
            u_desc_elites = np.zeros((0, int(c_bc_np.shape[0])), dtype=np.float64)
    archive_u_desc_np = (
        np.concatenate([np.asarray(u_desc_nom, dtype=np.float32)[None, :], np.asarray(u_desc_elites, dtype=np.float32)], axis=0)
        if sols.shape[0] > 0
        else np.asarray(u_desc_nom, dtype=np.float32)[None, :]
    )
    archive_u_desc_t = torch.as_tensor(archive_u_desc_np, dtype=torch.float32, device=device)
    c_bc_t = torch.as_tensor(c_bc_np, dtype=torch.float32, device=device)

    # Load locked Stage-5 actor checkpoint when available.
    actor_loaded = load_actor_stage(ck_dir, fps["actor"], device, base_policy=prior_pol)
    if actor_loaded is not None:
        actor, arch_descs = actor_loaded
    else:
        actor = LatentActor(
            cfg_s.world_model.latent_dim,
            int(c_bc_t.shape[0]),
            int(episodes[0].actions.shape[1]),
            hidden_dim=cfg_s.world_model.hidden_dim,
            base_policy=prior_pol,
            residual_scale=qd_cfg.residual_scale,
        ).to(device)
        if sols.shape[0] > 0:
            distill_s = torch.as_tensor(
                sample_uniform_states(wm_train_eps, max_states=20_000, rng=np.random.default_rng(seed + 6)),
                dtype=torch.float32,
                device=device,
            )
            distill_archive(
                actor, wm, sols, descs, distill_s, policy_spec, cfg_s.train, seed=seed, base_policy=prior_pol
            )
            arch_descs = torch.cat([c_bc_t.unsqueeze(0), torch.as_tensor(descs, dtype=torch.float32, device=device)], dim=0)
        else:
            arch_descs = c_bc_t.unsqueeze(0)
    actor.eval()

    zero_param = np.zeros(policy_spec.param_dim, dtype=np.float32)
    elites_with_bc = (
        np.concatenate([zero_param[None, :], np.asarray(sols, dtype=np.float32)], axis=0)
        if sols.shape[0] > 0
        else zero_param[None, :]
    )
    descs_with_bc = (
        np.concatenate([c_bc_np[None, :], np.asarray(descs, dtype=np.float32)], axis=0)
        if sols.shape[0] > 0
        else c_bc_np[None, :]
    )

    return {
        "task": task,
        "seed": seed,
        "cfg": cfg_s,
        "qd_cfg": qd_cfg,
        "env_id": env_id,
        "env_kwargs": env_kwargs,
        "max_steps": 200 if task == "pen" else 1000,
        "split": split,
        "wm_train_eps": wm_train_eps,
        "wm_val_eps": wm_val_eps,
        "desc_fn": desc_fn,
        "tensor_desc_fn": tensor_desc_fn,
        "wm": wm,
        "cals": cals,
        "cal": cal,
        "src": src_resolved,
        "nom_pol": nom_pol,
        "prior_pol": prior_pol,
        "actor": actor,
        "arch_descs": arch_descs,
        "archive_u_desc_t": archive_u_desc_t,
        "elites_with_bc": elites_with_bc,
        "descs_with_bc": descs_with_bc,
        "policy_spec": policy_spec,
        "zero_param": zero_param,
        "num_elites": int(sols.shape[0]),
        "ck_dir": ck_dir,
        "fps": fps,
        "priors_cfg": priors_cfg,
    }


def _eval_controller_suite(
    bundle: dict[str, Any],
    controllers: dict[str, Any],
    perts: list[Any],
    *,
    eval_episodes: int,
    device: torch.device,
    constraints: tuple[Any, ...] = (),
) -> dict[str, dict[str, Any]]:
    wm = bundle["wm"]
    out: dict[str, dict[str, Any]] = {}
    nom_pert = STANDARD_PERTURBATIONS[0]
    w_steps = 0 if device.type == "cpu" else 10
    for name, agent in controllers.items():
        if hasattr(wm, "_eval_graph_cache"):
            wm._eval_graph_cache.clear()
        per_p: dict[str, Any] = {}
        for pert in perts:
            summ = evaluate_agent_in_env(
                bundle["env_id"],
                agent,
                pert,
                num_episodes=eval_episodes,
                max_steps=bundle["max_steps"],
                seed=bundle["seed"] * 1000 + 500,
                device=device,
                gamma=bundle["cfg"].world_model.gamma,
                env_kwargs=bundle["env_kwargs"],
                warmup_steps=w_steps,
            )
            per_p[pert.name] = summ.to_dict()
        for c_spec in constraints:
            summ_c = evaluate_agent_in_env(
                bundle["env_id"],
                agent,
                nom_pert,
                num_episodes=eval_episodes,
                max_steps=bundle["max_steps"],
                seed=bundle["seed"] * 1000 + 500,
                device=device,
                gamma=bundle["cfg"].world_model.gamma,
                env_kwargs=bundle["env_kwargs"],
                warmup_steps=w_steps,
                constraint=c_spec,
                descriptor_fn=bundle["desc_fn"],
            )
            per_p[c_spec.name] = summ_c.to_dict()
        pers_keys = [p.name for p in perts if p.name != "nominal" and not p.name.startswith("sudden_")]
        sud_keys = [p.name for p in perts if p.name.startswith("sudden_")]
        all_sh = [p.name for p in perts if p.name != "nominal"]
        c_keys = [c.name for c in constraints]
        out[name] = {
            "nominal_return": per_p["nominal"]["mean_return"] if "nominal" in per_p else None,
            "nominal_alarm_rate": (
                (per_p["nominal"]["s2_rate"] + per_p["nominal"]["niche_switch_rate"])
                if "nominal" in per_p
                else None
            ),
            "persistent_return": float(np.mean([per_p[k]["mean_return"] for k in pers_keys])) if pers_keys else None,
            "sudden_post_fault_return": (
                float(np.mean([per_p[k]["mean_post_fault_return"] for k in sud_keys])) if sud_keys else None
            ),
            "shifted_step_ms": float(np.mean([per_p[k]["mean_step_ms"] for k in all_sh])) if all_sh else None,
            "shifted_s2_rate": float(np.mean([per_p[k]["s2_rate"] for k in all_sh])) if all_sh else None,
            "shifted_switch_rate": float(np.mean([per_p[k]["niche_switch_rate"] for k in all_sh])) if all_sh else None,
            "suite_a_violation_rate": (
                float(np.mean([per_p[k]["constraint_violation_rate"] for k in c_keys])) if c_keys else None
            ),
            "suite_a_fwr": (
                float(np.mean([per_p[k]["feasibility_weighted_return"] for k in c_keys])) if c_keys else None
            ),
            "suite_a_constrained_return": (
                float(np.mean([per_p[k]["constrained_return"] for k in c_keys])) if c_keys else None
            ),
            "per_condition": per_p,
        }
    return out


def run_calibration_4tasks_leakfree(
    tasks: list[str],
    seeds: list[int],
    cfg: CalibQDConfig,
    raw_cfg: dict[str, Any],
    *,
    checkpoint_root: Path,
    dataset_cache_dir: Path,
    output_dir: Path,
    device: torch.device,
) -> Path:
    """Verify leak-free D_val calibration (w=5 TD and H=25 MC targets) across all evaluated tasks."""
    out: dict[str, Any] = {"seeds": [int(s) for s in seeds], "tasks": {}}
    w = cfg.world_model.online_window
    h = cfg.world_model.horizon
    gamma = cfg.world_model.gamma
    splits_cfg = raw_cfg.get("splits", {"train_frac": 0.80, "cal_frac": 0.15})
    wm_val_frac = float(raw_cfg.get("training_priors", {}).get("wm_val_frac", 0.10))

    for task in tasks:
        ds_ids = raw_cfg.get("datasets", {}).get(task, DEFAULT_DATASETS[task])
        episodes, _, _ = load_minari_episodes(
            dataset_ids=ds_ids, task=task, gamma=gamma, min_episode_length=h, cache_dir=dataset_cache_dir
        )
        desc_fn, _ = get_task_hooks(task)
        per_seed: dict[str, Any] = {}
        for seed in seeds:
            set_seed(seed)
            cfg_s = replace(cfg, seed=seed)
            split = split_episodes(
                episodes,
                train_frac=float(splits_cfg.get("train_frac", 0.80)),
                cal_frac=float(splits_cfg.get("cal_frac", 0.15)),
                seed=seed,
            )
            rng_sp = np.random.default_rng(seed)
            n_val = max(1, round(wm_val_frac * len(split.train)))
            perm = rng_sp.permutation(len(split.train))
            wm_val_eps = [split.train[int(i)] for i in perm[:n_val]]
            wm_train_eps = [split.train[int(i)] for i in perm[n_val:]]
            ck_dir = checkpoint_root / task / f"checkpoints/seed_{seed}"
            wm_ckpt = ck_dir / "world_model.pt"
            if not wm_ckpt.is_file():
                raise FileNotFoundError(f"Missing cached world_model checkpoint: {wm_ckpt}")
            fps, _ = compute_stage_fingerprints(
                task=task,
                dataset_ids=ds_ids,
                cfg_seed=cfg_s,
                splits_cfg=splits_cfg,
                seed=seed,
                action_dim=int(episodes[0].actions.shape[1]),
                priors_cfg=raw_cfg.get("training_priors"),
                wm_train_eps=wm_train_eps,
                descriptor_fn=desc_fn,
            )
            wm = load_world_model_stage(ck_dir, fps["world_model"], device)
            if wm is None:
                raise RuntimeError(
                    f"World model checkpoint fingerprint mismatch at {wm_ckpt} (expected {fps['world_model'][:12]})."
                )
            wm.eval()
            cals = fit_calibrators(
                wm,
                split.cal,
                cfg_s,
                np.random.default_rng(seed + 3),
                device,
                desc_fn,
                sources=("value", "state_delta", "max", "rms"),
                val_episodes=wm_val_eps,
                use_mc_targets_for_horizon=True,
                tensor_descriptor_fn=get_tensor_descriptor_fn(task),
            )
            val_sl = sample_calibration_slices(
                wm_val_eps, horizon=w, rng=np.random.default_rng(seed + 5), device=device, descriptor_fn=desc_fn, gamma=gamma
            )
            val_td = compute_bootstrapped_td_targets(wm, val_sl, gamma)
            rhos_val = {
                src: float(
                    evaluate_uncertainty_ranking(
                        wm, c_obj, horizon=w, slices=val_sl, gamma=gamma, uncertainty_source=src, precomputed_td=val_td
                    )["spearman_rho"][src]
                    or -1.0
                )
                for src, c_obj in cals.items()
            }
            src_auto = max(rhos_val, key=lambda k: rhos_val[k])
            cal_auto = cals[src_auto]

            test_sl_w = sample_calibration_slices(
                split.test, horizon=w, rng=np.random.default_rng(seed + 101), device=device, descriptor_fn=desc_fn, gamma=gamma
            )
            test_sl_h = sample_calibration_slices(
                split.test, horizon=h, rng=np.random.default_rng(seed + 102), device=device,
                descriptor_fn=desc_fn, start_at_zero=True, gamma=gamma,
            )
            test_td_h = compute_bootstrapped_td_targets(wm, test_sl_h, gamma, use_mc_targets=True)
            eval_w = evaluate_uncertainty_ranking(
                wm, cal_auto, horizon=w, slices=test_sl_w, gamma=gamma, uncertainty_source=src_auto
            )
            eval_h = evaluate_uncertainty_ranking(
                wm, cal_auto, horizon=h, slices=test_sl_h, gamma=gamma, uncertainty_source=src_auto,
                precomputed_td=test_td_h,
            )
            per_seed[str(seed)] = {
                "selected_source": src_auto,
                "val_rhos": rhos_val,
                "w5": {
                    "overall_coverage": eval_w["mondrian_overall_coverage"],
                    "worst_stratum_coverage": eval_w["mondrian_min_stratum_coverage"],
                    "raw_1sigma_coverage": eval_w["raw_1sigma_coverage"],
                    "spearman_rho": eval_w["spearman_rho"][src_auto],
                    "strata_pass_090": bool(eval_w["mondrian_min_stratum_coverage"] >= 0.90),
                },
                "h25_mc": {
                    "overall_coverage": eval_h["mondrian_overall_coverage"],
                    "worst_stratum_coverage": eval_h["mondrian_min_stratum_coverage"],
                    "raw_1sigma_coverage": eval_h["raw_1sigma_coverage"],
                    "spearman_rho": eval_h["spearman_rho"][src_auto],
                    "strata_pass_090": bool(eval_h["mondrian_min_stratum_coverage"] >= 0.90),
                },
            }
            del wm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        w5_min = [per_seed[str(s)]["w5"]["worst_stratum_coverage"] for s in seeds]
        w5_ov = [per_seed[str(s)]["w5"]["overall_coverage"] for s in seeds]
        w5_rho = [per_seed[str(s)]["w5"]["spearman_rho"] for s in seeds if per_seed[str(s)]["w5"]["spearman_rho"] is not None]
        h25_min = [per_seed[str(s)]["h25_mc"]["worst_stratum_coverage"] for s in seeds]
        h25_ov = [per_seed[str(s)]["h25_mc"]["overall_coverage"] for s in seeds]
        out["tasks"][task] = {
            "per_seed": per_seed,
            "w5_overall": _mean_sd(w5_ov),
            "w5_worst_stratum": _mean_sd(w5_min),
            "w5_pass_count": int(sum(1 for v in w5_min if v >= 0.90)),
            "w5_rho": _mean_sd(w5_rho),
            "h25_overall": _mean_sd(h25_ov),
            "h25_worst_stratum": _mean_sd(h25_min),
            "h25_pass_count": int(sum(1 for v in h25_min if v >= 0.90)),
        }
    out_path = output_dir / "calibration_4tasks_leakfree.json"
    _atomic_write_json(out_path, out, sanitize=True)
    return out_path


def run_causal_suite(
    tasks: list[str],
    seeds: list[int],
    cfg: CalibQDConfig,
    raw_cfg: dict[str, Any],
    *,
    checkpoint_root: Path,
    dataset_cache_dir: Path,
    output_dir: Path,
    device: torch.device,
    eval_episodes: int,
    run_td3bc: bool,
    run_eta: bool,
    run_qd_cal: bool = True,
    perturbation_suite: str = "all",
    uncertainty_source: str = "auto",
) -> dict[str, Path]:
    """Run detector_4way, mpr_distillation, online_adapter_cmp, td3bc_plugin, eta_with_refs, and offline QD cal ablation."""
    det_res: dict[str, Any] = {"tasks": {}}
    mpr_res: dict[str, Any] = {"tasks": {}}
    adp_res: dict[str, Any] = {"tasks": {}}
    td3_res: dict[str, Any] = {"tasks": {}}
    eta_res: dict[str, Any] = {"tasks": {}, "parameter_swept": "adapted_niche_value_weight (Lemma 1 stale-V_nom weight eta)"}
    qd_cal_res: dict[str, Any] = {"tasks": {}}

    eff_pert_suite = "all" if perturbation_suite.strip().lower() == "dual" else perturbation_suite
    for task in tasks:
        perts_all = get_task_perturbations(task, eff_pert_suite)
        severe_perts = [p for p in perts_all if p.name in {"actuator_0.7x", "mass_1.5x", "friction_0.5x"}]
        det_seeds: dict[str, Any] = {}
        mpr_seeds: dict[str, Any] = {}
        adp_seeds: dict[str, Any] = {}
        td3_seeds: dict[str, Any] = {}
        eta_seeds: dict[str, Any] = {}
        qd_cal_seeds: dict[str, Any] = {}

        for seed in seeds:
            b = _build_seed_bundle(
                task,
                seed,
                cfg,
                raw_cfg,
                checkpoint_root=checkpoint_root,
                dataset_cache_dir=dataset_cache_dir,
                device=device,
                uncertainty_source=uncertainty_source,
            )
            ag_cfg = b["cfg"].agent
            wm = b["wm"]
            delta_std = wm.state_delta_anchor.delta_std if wm.state_delta_anchor is not None else None

            # 1) Single-factor suite: 4-way detector (holding adapter fixed), explicit-elite vs distilled
            #    (holding detector+adapter fixed), and 3-way adapter (holding detector fixed).
            controllers = {
                "bc": SingleElitePolicyAgent(wm, b["zero_param"], b["policy_spec"], niche_index=0, base_policy=b["nom_pol"]),
                "direct_takeover": DirectTakeoverBaseline(
                    b["actor"], wm, b["cal"], b["arch_descs"], config=ag_cfg,
                    uncertainty_source=b["src"], nominal_policy=b["nom_pol"],
                ),
                "calibqd_combined": DualProcessAgent(
                    b["actor"], wm, b["cal"], b["arch_descs"], config=replace(ag_cfg, detector_mode="combined"),
                    uncertainty_source=b["src"], nominal_policy=b["nom_pol"],
                ),
                "calibqd_rmse_only": DualProcessAgent(
                    b["actor"], wm, b["cal"], b["arch_descs"], config=replace(ag_cfg, detector_mode="rmse_only"),
                    uncertainty_source=b["src"], nominal_policy=b["nom_pol"],
                ),
                "calibqd_conformal_dyn": DualProcessAgent(
                    b["actor"], wm, b["cal"], b["arch_descs"], config=replace(ag_cfg, detector_mode="conformal_dyn"),
                    uncertainty_source=b["src"], nominal_policy=b["nom_pol"],
                ),
                "calibqd_conformal_only": DualProcessAgent(
                    b["actor"], wm, b["cal"], b["arch_descs"], config=replace(ag_cfg, detector_mode="conformal_only"),
                    uncertainty_source=b["src"], nominal_policy=b["nom_pol"],
                ),
                "mpr_matched": MatchedMultiPolicyRouterBaseline(
                    wm, b["elites_with_bc"], b["descs_with_bc"], b["policy_spec"], b["cal"],
                    config=ag_cfg, uncertainty_source=b["src"], base_policy=b["prior_pol"], nominal_policy=b["nom_pol"],
                ),
                "calibqd_diagonal": DualProcessAgent(
                    b["actor"], wm, b["cal"], b["arch_descs"],
                    config=replace(ag_cfg, adapter_type="diagonal_affine", adapter_validate_oos_mse=True),
                    uncertainty_source=b["src"], nominal_policy=b["nom_pol"],
                    archive_desc_uncertainty=b["archive_u_desc_t"], tensor_descriptor_fn=b["tensor_desc_fn"],
                ),
                "calibqd_diagonal_no_oos_check": DualProcessAgent(
                    b["actor"], wm, b["cal"], b["arch_descs"],
                    config=replace(ag_cfg, adapter_type="diagonal_affine", adapter_validate_oos_mse=False),
                    uncertainty_source=b["src"], nominal_policy=b["nom_pol"],
                    archive_desc_uncertainty=b["archive_u_desc_t"], tensor_descriptor_fn=b["tensor_desc_fn"],
                ),
                "calibqd_coupled_ridge": DualProcessAgent(
                    b["actor"], wm, b["cal"], b["arch_descs"], config=ag_cfg,
                    uncertainty_source=b["src"], nominal_policy=b["nom_pol"],
                    residual_adapter=CoupledFeatureRidgeAdapter(
                        state_dim=wm.state_dim, action_dim=wm.action_dim,
                        buffer_size=ag_cfg.residual_buffer_size, min_steps=ag_cfg.residual_min_steps,
                        ridge_lambda=ag_cfg.ridge_lambda, delta_std=delta_std, seed=seed,
                    ),
                ),
                "calibqd_online_sgd": DualProcessAgent(
                    b["actor"], wm, b["cal"], b["arch_descs"], config=ag_cfg,
                    uncertainty_source=b["src"], nominal_policy=b["nom_pol"],
                    residual_adapter=OnlineSGDDynamicsAdapter(
                        state_dim=wm.state_dim, action_dim=wm.action_dim,
                        buffer_size=ag_cfg.residual_buffer_size, min_steps=ag_cfg.residual_min_steps,
                        ridge_lambda=ag_cfg.ridge_lambda, delta_std=delta_std, seed=seed,
                    ),
                ),
            }
            ev = _eval_controller_suite(b, controllers, perts_all, eval_episodes=eval_episodes, device=device)
            locked_det_key = f"calibqd_{ag_cfg.detector_mode}"
            locked_distilled = ev.get(locked_det_key, ev["calibqd_conformal_dyn"])
            det_seeds[str(seed)] = {
                k: ev[k]
                for k in ("bc", "calibqd_combined", "calibqd_rmse_only", "calibqd_conformal_dyn", "calibqd_conformal_only")
            }
            mpr_seeds[str(seed)] = {
                "bc": ev["bc"],
                "calibqd_distilled": locked_distilled,
                "calibqd_combined": ev["calibqd_combined"],
                "mpr_matched": ev["mpr_matched"],
            }
            adp_seeds[str(seed)] = {
                "bc": ev["bc"],
                "calibqd_diagonal": ev["calibqd_diagonal"],
                "calibqd_diagonal_no_oos_check": ev["calibqd_diagonal_no_oos_check"],
                "calibqd_coupled_ridge": ev["calibqd_coupled_ridge"],
                "calibqd_online_sgd": ev["calibqd_online_sgd"],
            }

            if run_qd_cal:
                # Pillar-1 causal ablation: raw 1-sigma (unpenalized) vs split conformal vs PAC Mondrian in offline CMA-MAE.
                w_qd = b["cfg"].world_model.online_window
                h_qd = b["cfg"].world_model.horizon
                p_cfg = b["priors_cfg"]
                qd_starts = int(p_cfg.get("qd_start_states_count", 16))
                qd_use_mid = bool(p_cfg.get("use_mid_states", False))
                qd_mid_count = int(p_cfg.get("qd_mid_states_count", qd_starts))
                st_t = torch.as_tensor(
                    sample_initial_states(b["wm_train_eps"], count=qd_starts, rng=np.random.default_rng(seed + 8)),
                    dtype=torch.float32,
                    device=device,
                )
                mid_states_t = (
                    torch.as_tensor(
                        sample_mixed_states(
                            b["wm_train_eps"], count=qd_mid_count, horizon=h_qd, rng=np.random.default_rng(seed + 9)
                        ),
                        dtype=torch.float32,
                        device=device,
                    )
                    if qd_use_mid
                    else None
                )
                cal_split = fit_calibrators(
                    wm,
                    b["split"].cal,
                    b["cfg"],
                    np.random.default_rng(seed + 3),
                    device,
                    b["desc_fn"],
                    sources=(b["src"],),
                    val_episodes=b["wm_val_eps"],
                    use_mc_targets_for_horizon=True,
                    use_pac_horizons=(),
                    tensor_descriptor_fn=b["tensor_desc_fn"],
                )[b["src"]]
                cal_pac = fit_calibrators(
                    wm,
                    b["split"].cal,
                    b["cfg"],
                    np.random.default_rng(seed + 3),
                    device,
                    b["desc_fn"],
                    sources=(b["src"],),
                    val_episodes=b["wm_val_eps"],
                    use_mc_targets_for_horizon=True,
                    use_pac_horizons=(w_qd, h_qd),
                    tensor_descriptor_fn=b["tensor_desc_fn"],
                )[b["src"]]
                qd_variants: dict[str, Any] = {}
                for v_name, v_cal, v_unpen in (
                    ("qd_unpenalized_raw", b["cal"], True),
                    ("qd_split_conformal", cal_split, False),
                    ("qd_pac_mondrian", cal_pac, False),
                ):
                    qd_v, _ = evolve_repertoire(
                        wm,
                        v_cal,
                        st_t,
                        b["policy_spec"],
                        b["tensor_desc_fn"],
                        b["qd_cfg"],
                        h_qd,
                        seed=seed,
                        uncertainty_source=b["src"],
                        unpenalized=v_unpen,
                        require_state_anchor=True,
                        base_policy=b["prior_pol"],
                        nominal_policy=b["nom_pol"],
                        mid_states=mid_states_t,
                    )
                    v_sols, v_descs, v_objs = qd_v.elites()
                    if v_sols.shape[0] > 0:
                        order = np.argsort(v_objs)[::-1]
                        v_sols, v_descs = v_sols[order], v_descs[order]
                        v_elites = np.concatenate([b["zero_param"][None, :], np.asarray(v_sols, dtype=np.float32)], axis=0)
                        v_ds = np.concatenate([b["descs_with_bc"][:1], np.asarray(v_descs, dtype=np.float32)], axis=0)
                    else:
                        v_elites = b["zero_param"][None, :]
                        v_ds = b["descs_with_bc"][:1]
                    v_u_desc: torch.Tensor | None = None
                    if not v_unpen:
                        b_v_nom, u_v_nom = compute_elite_descriptor_uncertainty(
                            wm, v_cal, b["zero_param"][None, :], st_t, b["policy_spec"], h_qd, b["tensor_desc_fn"],
                            uncertainty_source=b["src"], base_policy=b["nom_pol"], mid_states=mid_states_t,
                        )
                        u_v_nom_eff = u_v_nom[0] + np.maximum(b_v_nom[0] - b["descs_with_bc"][0].astype(np.float64), 0.0)
                        if v_sols.shape[0] > 0:
                            b_v_el, u_v_el = compute_elite_descriptor_uncertainty(
                                wm, v_cal, v_sols, st_t, b["policy_spec"], h_qd, b["tensor_desc_fn"],
                                uncertainty_source=b["src"], base_policy=b["prior_pol"], mid_states=mid_states_t,
                            )
                            u_v_el_eff = u_v_el + np.maximum(b_v_el - np.asarray(v_descs, dtype=np.float64), 0.0)
                            u_v_all = np.concatenate([u_v_nom_eff[None, :], u_v_el_eff], axis=0)
                        else:
                            u_v_all = u_v_nom_eff[None, :]
                        v_u_desc = torch.as_tensor(u_v_all, dtype=torch.float32, device=device)
                    v_ag_cfg = replace(ag_cfg, use_conformal_desc_filter=not v_unpen)
                    qd_variants[v_name] = MatchedMultiPolicyRouterBaseline(
                        wm,
                        v_elites,
                        v_ds,
                        b["policy_spec"],
                        v_cal,
                        config=v_ag_cfg,
                        uncertainty_source=b["src"],
                        base_policy=b["prior_pol"],
                        nominal_policy=b["nom_pol"],
                        archive_desc_uncertainty=v_u_desc,
                        tensor_descriptor_fn=b["tensor_desc_fn"],
                    )
                ev_qd = _eval_controller_suite(
                    b, qd_variants, severe_perts or perts_all, eval_episodes=eval_episodes, device=device,
                    constraints=get_task_constraints(task),
                )
                qd_cal_seeds[str(seed)] = ev_qd

            if run_eta:
                eta_ctrls = {
                    "bc": controllers["bc"],
                    "direct_takeover": controllers["direct_takeover"],
                    **{
                        f"eta_{eta:.2f}": DualProcessAgent(
                            b["actor"], wm, b["cal"], b["arch_descs"], config=ag_cfg,
                            uncertainty_source=b["src"], nominal_policy=b["nom_pol"],
                            adapted_niche_value_weight=eta,
                        )
                        for eta in (0.0, 0.25, 0.5, 1.0)
                    },
                }
                eta_seeds[str(seed)] = _eval_controller_suite(
                    b, eta_ctrls, severe_perts, eval_episodes=eval_episodes, device=device
                )

            if run_td3bc:
                p_cfg = b["priors_cfg"]
                td3_pol = load_td3bc_stage(b["ck_dir"], b["fps"]["td3bc"], device)
                if td3_pol is None:
                    tr_s, tr_a, tr_r, tr_ns, tr_d = sample_uniform_transitions(
                        b["wm_train_eps"],
                        max_samples=int(p_cfg.get("nom_bc_max_samples", 200_000)),
                        rng=np.random.default_rng(seed + 41),
                    )
                    td3_pol, _ = train_td3bc_policy(
                        wm,
                        torch.as_tensor(tr_s, dtype=torch.float32, device=device),
                        torch.as_tensor(tr_a, dtype=torch.float32, device=device),
                        torch.as_tensor(tr_r, dtype=torch.float32, device=device),
                        torch.as_tensor(tr_ns, dtype=torch.float32, device=device),
                        torch.as_tensor(tr_d, dtype=torch.float32, device=device),
                        hidden_dim=int(p_cfg.get("nom_bc_hidden_dim", 256)),
                        num_steps=15_000,
                        batch_size=int(p_cfg.get("nom_bc_batch_size", 512)),
                        seed=seed,
                    )
                    if b["ck_dir"].is_dir():
                        save_td3bc_stage(
                            b["ck_dir"], td3_pol, b["fps"]["td3bc"], metadata={"task": task, "seed": seed}
                        )
                td3_ctrls = {
                    "td3bc": SingleElitePolicyAgent(wm, b["zero_param"], b["policy_spec"], niche_index=0, base_policy=td3_pol),
                    "calibqd_td3bc": DualProcessAgent(
                        b["actor"], wm, b["cal"], b["arch_descs"], config=ag_cfg,
                        uncertainty_source=b["src"], nominal_policy=td3_pol,
                    ),
                    "dt_td3bc": DirectTakeoverBaseline(
                        b["actor"], wm, b["cal"], b["arch_descs"], config=ag_cfg,
                        uncertainty_source=b["src"], nominal_policy=td3_pol,
                    ),
                }
                ev_td3 = _eval_controller_suite(b, td3_ctrls, perts_all, eval_episodes=eval_episodes, device=device)
                td3_seeds[str(seed)] = {"bc": ev["bc"], "calibqd_bc": locked_distilled, **ev_td3}

            print(
                f"[causal {task} seed={seed}] src={b['src']} elites={b['num_elites']} "
                f"cdyn={ev['calibqd_conformal_dyn']['persistent_return']:.1f} "
                f"comb={ev['calibqd_combined']['persistent_return']:.1f} "
                f"diag={ev['calibqd_diagonal']['persistent_return']:.1f} "
                f"cr={ev['calibqd_coupled_ridge']['persistent_return']:.1f} "
                f"mpr={ev['mpr_matched']['persistent_return']:.1f} "
                f"sgd={ev['calibqd_online_sgd']['persistent_return']:.1f}",
                flush=True,
            )
            del b
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        def _agg(seed_map: dict[str, Any], methods: list[str], ref: str) -> dict[str, Any]:
            agg_m: dict[str, Any] = {}
            for m in methods:
                nom_v = [seed_map[str(s)][m]["nominal_return"] for s in seeds if seed_map[str(s)][m]["nominal_return"] is not None]
                pers_v = [seed_map[str(s)][m]["persistent_return"] for s in seeds if seed_map[str(s)][m]["persistent_return"] is not None]
                sud_v = [seed_map[str(s)][m]["sudden_post_fault_return"] for s in seeds if seed_map[str(s)][m]["sudden_post_fault_return"] is not None]
                ms_v = [seed_map[str(s)][m]["shifted_step_ms"] for s in seeds if seed_map[str(s)][m]["shifted_step_ms"] is not None]
                s2_v = [seed_map[str(s)][m]["shifted_s2_rate"] for s in seeds if seed_map[str(s)][m]["shifted_s2_rate"] is not None]
                al_v = [seed_map[str(s)][m]["nominal_alarm_rate"] for s in seeds if seed_map[str(s)][m]["nominal_alarm_rate"] is not None]
                sa_viol = [seed_map[str(s)][m].get("suite_a_violation_rate") for s in seeds if seed_map[str(s)][m].get("suite_a_violation_rate") is not None]
                sa_fwr = [seed_map[str(s)][m].get("suite_a_fwr") for s in seeds if seed_map[str(s)][m].get("suite_a_fwr") is not None]
                sa_cret = [seed_map[str(s)][m].get("suite_a_constrained_return") for s in seeds if seed_map[str(s)][m].get("suite_a_constrained_return") is not None]
                entry: dict[str, Any] = {
                    "nominal_return": _mean_sd(nom_v),
                    "nominal_alarm_rate": _mean_sd(al_v),
                    "persistent_return": _mean_sd(pers_v),
                    "sudden_post_fault_return": _mean_sd(sud_v),
                    "shifted_step_ms": _mean_sd(ms_v),
                    "shifted_s2_rate": _mean_sd(s2_v),
                }
                if sa_viol:
                    entry["suite_a_violation_rate"] = _mean_sd(sa_viol)
                if sa_fwr:
                    entry["suite_a_fwr"] = _mean_sd(sa_fwr)
                if sa_cret:
                    entry["suite_a_constrained_return"] = _mean_sd(sa_cret)
                if m != ref and len(pers_v) == len(seeds):
                    ref_v = [seed_map[str(s)][ref]["persistent_return"] for s in seeds]
                    deltas = [a - b for a, b in zip(pers_v, ref_v, strict=True)]
                    entry["delta_vs_ref"] = {
                        **_mean_sd(deltas),
                        "p_perm": paired_permutation_pvalue(pers_v, ref_v, seed=42),
                    }
                agg_m[m] = entry
            p_keys = [m for m in methods if "delta_vs_ref" in agg_m[m]]
            raw_ps = [float(agg_m[m]["delta_vs_ref"]["p_perm"]) for m in p_keys]
            for m_k, p_h, q_b in zip(p_keys, _holm_bonferroni(raw_ps), _benjamini_hochberg(raw_ps), strict=True):
                agg_m[m_k]["delta_vs_ref"]["p_holm"] = p_h
                agg_m[m_k]["delta_vs_ref"]["q_bh"] = q_b
            return {"per_seed": seed_map, "summary": agg_m}

        det_res["tasks"][task] = _agg(
            det_seeds,
            ["bc", "calibqd_combined", "calibqd_rmse_only", "calibqd_conformal_dyn", "calibqd_conformal_only"],
            "calibqd_conformal_dyn",
        )
        mpr_res["tasks"][task] = _agg(
            mpr_seeds, ["bc", "calibqd_distilled", "calibqd_combined", "mpr_matched"], "mpr_matched"
        )
        adp_res["tasks"][task] = _agg(
            adp_seeds,
            ["bc", "calibqd_diagonal", "calibqd_diagonal_no_oos_check", "calibqd_coupled_ridge", "calibqd_online_sgd"],
            "calibqd_diagonal",
        )
        if run_eta:
            eta_res["tasks"][task] = _agg(
                eta_seeds, ["bc", "direct_takeover", "eta_0.00", "eta_0.25", "eta_0.50", "eta_1.00"], "eta_0.00"
            )
        if run_td3bc:
            td3_res["tasks"][task] = _agg(
                td3_seeds, ["bc", "calibqd_bc", "td3bc", "calibqd_td3bc", "dt_td3bc"], "td3bc"
            )
        if run_qd_cal:
            qd_cal_res["tasks"][task] = _agg(
                qd_cal_seeds, ["qd_unpenalized_raw", "qd_split_conformal", "qd_pac_mondrian"], "qd_unpenalized_raw"
            )

    paths: dict[str, Path] = {}
    for name, data in (
        ("detector_3way", det_res),
        ("mpr_distillation", mpr_res),
        ("online_adapter_cmp", adp_res),
    ):
        p = output_dir / f"{name}.json"
        _atomic_write_json(p, data, sanitize=True)
        paths[name] = p
    if run_eta:
        p = output_dir / "eta_with_refs.json"
        _atomic_write_json(p, eta_res, sanitize=True)
        paths["eta_with_refs"] = p
    if run_td3bc:
        p = output_dir / "td3bc_plugin.json"
        _atomic_write_json(p, td3_res, sanitize=True)
        paths["td3bc_plugin"] = p
    if run_qd_cal:
        p = output_dir / "qd_calibration_ablation.json"
        _atomic_write_json(p, qd_cal_res, sanitize=True)
        paths["qd_calibration_ablation"] = p
    return paths


def main(argv: list[str] | None = None) -> int:
    apply_torch_thread_env()
    parser = argparse.ArgumentParser(description="Run causal ablations, offline QD calibration, and leak-free calibration checks.")
    parser.add_argument("--config", type=Path, default=Path("configs/positive_eval_locked.json"))
    parser.add_argument("--tasks", nargs="+", default=["walker2d", "hopper", "halfcheetah", "pen"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--checkpoint-root", type=Path, default=Path("outputs/benchmarks_heldout"))
    parser.add_argument("--dataset-cache-dir", type=Path, default=Path("outputs/benchmarks_heldout/.dataset_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ablations_heldout"))
    parser.add_argument(
        "--perturbation-suite",
        type=str,
        default="full",
        choices=["standard", "moderate", "faults", "all", "full", "dual"],
    )
    parser.add_argument("--uncertainty-source", type=str, default="auto", choices=["auto", "value", "state_delta", "max", "rms"])
    parser.add_argument("--skip-calibration", action="store_true")
    parser.add_argument("--skip-causal", action="store_true")
    parser.add_argument("--skip-td3bc", action="store_true")
    parser.add_argument("--skip-eta", action="store_true")
    parser.add_argument("--skip-qd-cal", action="store_true")
    args = parser.parse_args(argv)

    raw_cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cfg = CalibQDConfig.from_json(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not args.skip_calibration:
        p_cal = run_calibration_4tasks_leakfree(
            args.tasks,
            args.seeds,
            cfg,
            raw_cfg,
            checkpoint_root=args.checkpoint_root,
            dataset_cache_dir=args.dataset_cache_dir,
            output_dir=args.output_dir,
            device=device,
        )
        print(f"Saved leak-free calibration report: {p_cal}", flush=True)

    if not args.skip_causal:
        paths = run_causal_suite(
            args.tasks,
            args.seeds,
            cfg,
            raw_cfg,
            checkpoint_root=args.checkpoint_root,
            dataset_cache_dir=args.dataset_cache_dir,
            output_dir=args.output_dir,
            device=device,
            eval_episodes=args.eval_episodes,
            run_td3bc=not args.skip_td3bc,
            run_eta=not args.skip_eta,
            run_qd_cal=not args.skip_qd_cal,
            perturbation_suite=args.perturbation_suite,
            uncertainty_source=args.uncertainty_source,
        )
        print("Saved causal ablation reports:", {k: str(v) for k, v in paths.items()}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
