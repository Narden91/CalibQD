"""Reproducible multi-seed benchmark runner comparing CalibQD against matched baselines."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import inspect
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from calibqd import (
    STANDARD_PERTURBATIONS,
    ActionProjectedPolicyAgent,
    AlwaysOnMPCBaseline,
    CalibQDConfig,
    CoupledFeatureRidgeAdapter,
    DirectTakeoverBaseline,
    DualProcessAgent,
    FastHorizonSampler,
    LatentActor,
    MatchedMultiPolicyRouterBaseline,
    MultiPolicyRouterBaseline,
    OnlineSGDDynamicsAdapter,
    RvSPolicyAgent,
    SingleElitePolicyAgent,
    UnadaptedOOSMPPIBaseline,
    ValueEnsemble,
    bootstrap_ci,
    compute_bc_descriptor,
    compute_bootstrapped_td_targets,
    compute_elite_descriptor_uncertainty,
    distill_archive,
    evaluate_agent_in_env,
    evaluate_uncertainty_ranking,
    evolve_repertoire,
    fit_calibrators,
    get_task_constraints,
    get_task_hooks,
    get_tensor_descriptor_fn,
    load_minari_episodes,
    paired_permutation_pvalue,
    resolve_device,
    sample_calibration_slices,
    sample_initial_states,
    sample_uniform_state_actions,
    sample_uniform_states,
    sample_uniform_transitions,
    sample_uniform_transitions_with_descriptors,
    set_seed,
    split_episodes,
    train_base_bc_policy,
    train_iql_policy,
    train_mobile_mopo_policy,
    train_rvs_policy,
    train_td3bc_policy,
    train_world_model,
)
from calibqd._runtime import apply_torch_thread_env
from calibqd.checkpoints import (
    _atomic_write_json,
    compute_stage_fingerprints,
    load_actor_stage,
    load_archive_stage,
    load_calibrators_stage,
    load_iql_stage,
    load_mobile_mopo_stage,
    load_priors_stage,
    load_rvs_stage,
    load_td3bc_stage,
    load_world_model_stage,
    save_actor_stage,
    save_archive_stage,
    save_calibrators_stage,
    save_iql_stage,
    save_mobile_mopo_stage,
    save_priors_stage,
    save_rvs_stage,
    save_td3bc_stage,
    save_world_model_stage,
)
from calibqd.checkpoints import sanitize_json as _sanitize_json
from calibqd.datasets import (
    compute_train_desc_ranges,
    filter_top_return_episodes,
    measure_descriptor_coverage,
    sample_mixed_states,
    sample_return_weighted_state_actions,
)
from calibqd.environments import get_task_perturbations

DEFAULT_TASK_DATASETS: dict[str, list[str]] = {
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


_NOM_BC_TOP_QUANTILE: float = 0.20
_NOM_BC_MAX_SAMPLES: int = 100_000
_NOM_BC_HIDDEN_DIM: int = 256
_NOM_BC_EPOCHS: int = 40
_NOM_BC_BATCH_SIZE: int = 512
_PRIOR_BC_MAX_SAMPLES: int = 50_000
_PRIOR_BC_HIDDEN_DIM: int = 128
_PRIOR_BC_EPOCHS: int = 20
_PRIOR_BC_BATCH_SIZE: int = 512
_QD_START_STATES_COUNT: int = 4
_POLICY_HIDDEN_DIM: int = 8
_POLICY_ACTION_SCALE: float = 1.0
_DISTILL_MAX_STATES: int = 20_000
_WM_VAL_FRAC: float = 0.10


def _call_load_episodes(
    dataset_ids: list[str],
    task: str,
    gamma: float,
    max_episodes: int | None,
    min_episode_length: int,
    dataset_cache_dir: Path | None,
) -> tuple[list[Any], str, dict[str, Any]]:
    kwargs: dict[str, Any] = {
        "dataset_ids": dataset_ids,
        "task": task,
        "gamma": gamma,
        "max_episodes": max_episodes,
        "min_episode_length": min_episode_length,
    }
    if dataset_cache_dir is not None:
        params = inspect.signature(load_minari_episodes).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_var_kw or "cache_dir" in params:
            kwargs["cache_dir"] = dataset_cache_dir
    return load_minari_episodes(**kwargs)


def run_single_seed(
    task: str,
    dataset_ids: list[str],
    cfg: CalibQDConfig,
    splits_cfg: Mapping[str, float],
    seed: int,
    eval_episodes: int,
    max_eval_steps: int,
    uncertainty_source: str,
    max_episodes: int | None = None,
    perturbation_suite: str = "standard",
    checkpoint_dir: Path | None = None,
    world_model_mirror_path: Path | None = None,
    dataset_cache_dir: Path | None = None,
    priors_cfg: Mapping[str, Any] | None = None,
    always_on_cfg: Mapping[str, Any] | None = None,
    include_extended_baselines: bool = False,
) -> dict[str, Any]:
    """Train CalibQD and matched baselines on identical splits and evaluate across physics shifts."""
    cfg_seed = replace(cfg, seed=seed)
    set_seed(seed)
    device = resolve_device(cfg_seed.train.device)
    descriptor_fn, _ = get_task_hooks(task)
    tensor_desc_fn = get_tensor_descriptor_fn(task)
    h, gamma = cfg_seed.world_model.horizon, cfg_seed.world_model.gamma

    p_cfg = priors_cfg or {}
    nom_top_q = float(p_cfg.get("nom_bc_top_quantile", _NOM_BC_TOP_QUANTILE))
    nom_max_samples = int(p_cfg.get("nom_bc_max_samples", _NOM_BC_MAX_SAMPLES))
    nom_hidden_dim = int(p_cfg.get("nom_bc_hidden_dim", _NOM_BC_HIDDEN_DIM))
    nom_epochs = int(p_cfg.get("nom_bc_epochs", _NOM_BC_EPOCHS))
    nom_batch_size = int(p_cfg.get("nom_bc_batch_size", _NOM_BC_BATCH_SIZE))
    prior_max_samples = int(p_cfg.get("prior_bc_max_samples", _PRIOR_BC_MAX_SAMPLES))
    prior_hidden_dim = int(p_cfg.get("prior_bc_hidden_dim", _PRIOR_BC_HIDDEN_DIM))
    prior_epochs = int(p_cfg.get("prior_bc_epochs", _PRIOR_BC_EPOCHS))
    prior_batch_size = int(p_cfg.get("prior_bc_batch_size", _PRIOR_BC_BATCH_SIZE))
    prior_return_beta = float(p_cfg.get("prior_return_weighted_beta", 0.0))
    cond_decouple_cov = float(p_cfg.get("conditional_decouple_coverage", 1.0))
    prior_use_raw = bool(p_cfg.get("prior_use_raw_state", False))
    qd_start_states_count = int(p_cfg.get("qd_start_states_count", _QD_START_STATES_COUNT))
    qd_use_mid_states = bool(p_cfg.get("use_mid_states", False))
    qd_mid_states_count = int(p_cfg.get("qd_mid_states_count", qd_start_states_count))
    horizon_matched_desc_ranges = bool(p_cfg.get("horizon_matched_desc_ranges", False))
    distill_max_states = int(p_cfg.get("distill_max_states", _DISTILL_MAX_STATES))
    wm_val_frac = float(p_cfg.get("wm_val_frac", _WM_VAL_FRAC))

    episodes, env_id, env_kwargs = _call_load_episodes(
        dataset_ids=dataset_ids,
        task=task,
        gamma=gamma,
        max_episodes=max_episodes,
        min_episode_length=h,
        dataset_cache_dir=dataset_cache_dir,
    )
    train_frac = float(splits_cfg.get("train_frac", 0.80))
    cal_frac = float(splits_cfg.get("cal_frac", 0.15))
    split = split_episodes(
        episodes,
        train_frac=train_frac,
        cal_frac=cal_frac,
        seed=seed,
    )
    if len(split.train) < 2:
        raise ValueError(
            f"split.train must contain at least 2 episodes to carve wm_val and wm_train, got {len(split.train)}."
        )

    rng = np.random.default_rng(seed)
    n_val = max(1, round(wm_val_frac * len(split.train)))
    perm = rng.permutation(len(split.train))
    wm_val_eps = [split.train[int(i)] for i in perm[:n_val]]
    wm_train_eps = [split.train[int(i)] for i in perm[n_val:]]

    sample_ep = episodes[0]
    state_dim = int(sample_ep.states.shape[1])
    action_dim = int(sample_ep.actions.shape[1])
    desc_dim = int(sample_ep.descriptor.shape[0])
    aux_dim = int(sample_ep.aux_targets.shape[1])

    stage_dir = None if checkpoint_dir is None else Path(checkpoint_dir)
    fps, policy_spec = compute_stage_fingerprints(
        task=task,
        dataset_ids=dataset_ids,
        cfg_seed=cfg_seed,
        splits_cfg=splits_cfg,
        seed=seed,
        action_dim=action_dim,
        max_episodes=max_episodes,
        uncertainty_source=uncertainty_source,
        priors_cfg=priors_cfg,
        wm_train_eps=wm_train_eps,
        descriptor_fn=descriptor_fn,
    )
    fp_wm = fps["world_model"]
    fp_cal = fps["calibrators"]
    fp_priors = fps["priors"]
    fp_iql = fps["iql"]
    fp_rvs = fps["rvs"]
    fp_mobile = fps["mobile_mopo"]
    fp_td3bc = fps["td3bc"]
    nom_policy_type = str(p_cfg.get("nominal_policy_type", "bc")).strip().lower()
    use_stage1_baselines = bool(p_cfg.get("stage1_baselines", False))

    # --- Stage 2: World Model ---
    wm = None if stage_dir is None else load_world_model_stage(stage_dir, fp_wm, device)
    if wm is None:
        wm = ValueEnsemble(state_dim, action_dim, desc_dim, aux_dim=aux_dim, config=cfg_seed.world_model).to(device)
        wm.fit_normalizers(wm_train_eps)

        train_sampler = FastHorizonSampler(
            wm_train_eps, horizon=h, device=device, tensor_descriptor_fn=tensor_desc_fn, seed=seed + 1, gamma=gamma
        )
        val_sampler = FastHorizonSampler(
            wm_val_eps, horizon=h, device=device, tensor_descriptor_fn=tensor_desc_fn, seed=seed + 2, gamma=gamma
        )
        train_world_model(wm, train_sampler.sample, val_sampler.sample, cfg_seed.train, seed=seed, device=device)
        del train_sampler, val_sampler
        if stage_dir is not None:
            save_world_model_stage(
                stage_dir,
                wm,
                fp_wm,
                metadata={"task": task, "seed": seed, "env_id": env_id},
                mirror_path=world_model_mirror_path,
            )
    elif world_model_mirror_path is not None and not Path(world_model_mirror_path).is_file():
        save_world_model_stage(
            stage_dir,
            wm,
            fp_wm,
            metadata={"task": task, "seed": seed, "env_id": env_id},
            mirror_path=world_model_mirror_path,
            write_primary=False,
        )

    # --- Stage 3a: Calibrators (fit & cache all supported sources for <2 ms overhead) ---
    cal_sources: tuple[str, ...] = (
        ("value", "state_delta", "max", "rms") if wm.state_delta_anchor is not None else ("value",)
    )
    calibrators = None if stage_dir is None else load_calibrators_stage(stage_dir, fp_cal)
    if calibrators is None:
        calibrators = fit_calibrators(
            wm,
            split.cal,
            cfg_seed,
            np.random.default_rng(seed + 3),
            device,
            descriptor_fn,
            sources=cal_sources,
            val_episodes=wm_val_eps,
            use_mc_targets_for_horizon=True,
            tensor_descriptor_fn=tensor_desc_fn,
        )
        if stage_dir is not None:
            save_calibrators_stage(
                stage_dir, calibrators, fp_cal, metadata={"task": task, "seed": seed, "sources": list(cal_sources)}
            )
    resolved_uncertainty_source = uncertainty_source
    if uncertainty_source == "auto":
        w = cfg_seed.world_model.online_window
        val_slices_w = sample_calibration_slices(
            wm_val_eps,
            horizon=w,
            rng=np.random.default_rng(seed + 5),
            device=device,
            descriptor_fn=descriptor_fn,
            gamma=gamma,
        )
        val_td_w = compute_bootstrapped_td_targets(wm, val_slices_w, gamma)
        val_rho_by_src: dict[str, float] = {}
        for src, cal_obj in calibrators.items():
            val_eval = evaluate_uncertainty_ranking(
                wm, cal_obj, horizon=w, slices=val_slices_w, gamma=gamma, uncertainty_source=src, precomputed_td=val_td_w
            )
            rho_val = val_eval["spearman_rho"][src]
            val_rho_by_src[src] = float(rho_val) if rho_val is not None else -1.0
        resolved_uncertainty_source = max(val_rho_by_src, key=lambda k: val_rho_by_src[k])
    if resolved_uncertainty_source not in calibrators:
        raise ValueError(
            f"uncertainty_source={resolved_uncertainty_source!r} requires world_model.state_delta_anchor."
        )
    calibrator = calibrators[resolved_uncertainty_source]

    # --- Stage 3b: Decoupled BC Priors (pi_bc + pi_prior) and optional Tier-1 IQL ---
    priors_loaded = None if stage_dir is None else load_priors_stage(stage_dir, fp_priors, device)
    if priors_loaded is not None:
        bc_policy, prior_policy = priors_loaded
    else:
        bc_eps = filter_top_return_episodes(wm_train_eps, top_quantile=nom_top_q)
        bc_s_np, bc_a_np = sample_uniform_state_actions(
            bc_eps, max_samples=nom_max_samples, rng=np.random.default_rng(seed + 7)
        )
        bc_policy, _ = train_base_bc_policy(
            wm,
            torch.as_tensor(bc_s_np, dtype=torch.float32, device=device),
            torch.as_tensor(bc_a_np, dtype=torch.float32, device=device),
            hidden_dim=nom_hidden_dim,
            epochs=nom_epochs,
            batch_size=nom_batch_size,
            seed=seed,
            use_raw_state=True,
        )
        prior_source_eps = wm_train_eps
        if cond_decouple_cov < 1.0:
            nom_cov = measure_descriptor_coverage(bc_eps, wm_train_eps)
            if nom_cov >= cond_decouple_cov:
                # Nominal top-quantile episodes already span the behavior space (e.g. Hopper):
                # anchor the latent prior on higher-return top-50% episodes to avoid variance blowup.
                prior_source_eps = filter_top_return_episodes(wm_train_eps, top_quantile=0.50)
        if prior_return_beta > 0.0:
            prior_s_np, prior_a_np, prior_w_np = sample_return_weighted_state_actions(
                prior_source_eps,
                max_samples=prior_max_samples,
                rng=np.random.default_rng(seed + 17),
                beta=prior_return_beta,
            )
            prior_weights: np.ndarray | None = prior_w_np
        else:
            prior_s_np, prior_a_np = sample_uniform_state_actions(
                prior_source_eps, max_samples=prior_max_samples, rng=np.random.default_rng(seed + 17)
            )
            prior_weights = None
        prior_policy, _ = train_base_bc_policy(
            wm,
            torch.as_tensor(prior_s_np, dtype=torch.float32, device=device),
            torch.as_tensor(prior_a_np, dtype=torch.float32, device=device),
            hidden_dim=prior_hidden_dim,
            epochs=prior_epochs,
            batch_size=prior_batch_size,
            seed=seed + 1,
            sample_weights=prior_weights,
            use_raw_state=prior_use_raw,
            fit_obs_norm_from_data=prior_use_raw,
        )
        if stage_dir is not None:
            save_priors_stage(
                stage_dir, bc_policy, prior_policy, fp_priors, metadata={"task": task, "seed": seed}
            )

    iql_policy = None
    if nom_policy_type == "iql" or use_stage1_baselines:
        iql_policy = None if stage_dir is None else load_iql_stage(stage_dir, fp_iql, device)
        if iql_policy is None:
            iql_max_samples = int(p_cfg.get("iql_max_samples", nom_max_samples))
            tr_s, tr_a, tr_r, tr_ns, tr_d = sample_uniform_transitions(
                wm_train_eps,
                max_samples=iql_max_samples,
                rng=np.random.default_rng(seed + 51),
                ignore_timeouts=True,
            )
            iql_policy, _ = train_iql_policy(
                wm,
                tr_s,
                tr_a,
                tr_r,
                tr_ns,
                tr_d,
                hidden_dim=int(p_cfg.get("iql_hidden_dim", nom_hidden_dim)),
                num_steps=int(p_cfg.get("iql_num_steps", 40_000)),
                batch_size=int(p_cfg.get("iql_batch_size", 256)),
                lr=float(p_cfg.get("iql_lr", 3e-4)),
                actor_lr=float(p_cfg.get("iql_actor_lr", 5e-4)),
                gamma=gamma,
                expectile=float(p_cfg.get("iql_expectile", 0.7)),
                actor_mode=str(p_cfg.get("iql_actor_mode", "ddpg_bc")),
                q_alpha=float(p_cfg.get("iql_q_alpha", 0.5)),
                beta=float(p_cfg.get("iql_beta", 3.0)),
                seed=seed,
            )
            if stage_dir is not None:
                save_iql_stage(stage_dir, iql_policy, fp_iql, metadata={"task": task, "seed": seed})
    nominal_policy = iql_policy if (nom_policy_type == "iql" and iql_policy is not None) else bc_policy

    # --- Stage 4: QD Archive ---
    if resolved_uncertainty_source != uncertainty_source:
        fps, policy_spec = compute_stage_fingerprints(
            task=task,
            dataset_ids=dataset_ids,
            cfg_seed=cfg_seed,
            splits_cfg=splits_cfg,
            seed=seed,
            action_dim=action_dim,
            max_episodes=max_episodes,
            uncertainty_source=resolved_uncertainty_source,
            priors_cfg=priors_cfg,
            wm_train_eps=wm_train_eps,
            descriptor_fn=descriptor_fn,
        )
    fp_archive = fps["archive"]
    fp_actor = fps["actor"]
    fp_archive_uncal = fps["archive_uncal"]
    fp_actor_uncal = fps["actor_uncal"]
    qd_cfg_eff = cfg_seed.qd
    if qd_cfg_eff.auto_desc_ranges:
        if horizon_matched_desc_ranges:
            fitted_ranges = compute_train_desc_ranges(
                wm_train_eps,
                horizon=h,
                descriptor_fn=descriptor_fn,
                rng=np.random.default_rng(seed + 19),
            )
        else:
            fitted_ranges = compute_train_desc_ranges(wm_train_eps)
        qd_cfg_eff = replace(qd_cfg_eff, desc_ranges=fitted_ranges)
    start_states = torch.as_tensor(
        sample_initial_states(wm_train_eps, count=qd_start_states_count, rng=np.random.default_rng(seed + 8)),
        dtype=torch.float32,
        device=device,
    )
    mid_states_t: torch.Tensor | None = None
    if qd_use_mid_states:
        mid_states_t = torch.as_tensor(
            sample_mixed_states(
                wm_train_eps,
                count=qd_mid_states_count,
                horizon=h,
                rng=np.random.default_rng(seed + 9),
            ),
            dtype=torch.float32,
            device=device,
        )
    archive_loaded = None if stage_dir is None else load_archive_stage(stage_dir, fp_archive)
    if archive_loaded is not None:
        sols = archive_loaded["solutions"]
        descs = archive_loaded["descriptors"]
        objs = archive_loaded["objectives"]
        c_bc_np = archive_loaded["bc_descriptor"]
        u_desc_elites = archive_loaded.get("desc_uncertainty")
        u_desc_nom = archive_loaded.get("bc_desc_uncertainty")
    else:
        qd, hist = evolve_repertoire(
            wm,
            calibrator,
            start_states,
            policy_spec,
            tensor_desc_fn,
            qd_cfg_eff,
            h,
            seed=seed,
            uncertainty_source=resolved_uncertainty_source,
            unpenalized=False,
            threshold_min=None,
            require_state_anchor=wm.state_delta_anchor is not None,
            base_policy=prior_policy,
            nominal_policy=nominal_policy,
            mid_states=mid_states_t,
        )
        sols, descs, objs = qd.elites()
        if sols.shape[0] > 0:
            order = np.argsort(objs)[::-1]
            sols, descs, objs = sols[order], descs[order], objs[order]

        raw_c_bc = hist.get("bc_descriptor")
        if raw_c_bc is None:
            raw_c_bc = compute_bc_descriptor(
                world_model=wm,
                calibrator=calibrator,
                start_states=start_states,
                policy_spec=policy_spec,
                descriptor_fn=tensor_desc_fn,
                horizon=h,
                uncertainty_source=resolved_uncertainty_source,
                base_policy=nominal_policy,
            )
        c_bc_np = np.asarray(raw_c_bc, dtype=np.float32).reshape(-1)
        zero_sol = np.zeros((1, policy_spec.param_dim), dtype=np.float64)
        b_nom_upper, u_desc_nom_2d = compute_elite_descriptor_uncertainty(
            wm, calibrator, zero_sol, start_states, policy_spec, h, tensor_desc_fn,
            uncertainty_source=resolved_uncertainty_source, base_policy=nominal_policy, mid_states=mid_states_t,
        )
        # Fold any steady-state mid_states excess into effective upper bound so LatentActor keeps exact distilled c.
        u_desc_nom = (u_desc_nom_2d[0] + np.maximum(b_nom_upper[0] - c_bc_np.astype(np.float64), 0.0)).astype(np.float32)
        if sols.shape[0] > 0:
            b_el_upper, u_desc_el_raw = compute_elite_descriptor_uncertainty(
                wm, calibrator, sols, start_states, policy_spec, h, tensor_desc_fn,
                uncertainty_source=resolved_uncertainty_source, base_policy=prior_policy, mid_states=mid_states_t,
            )
            u_desc_elites = u_desc_el_raw + np.maximum(b_el_upper - np.asarray(descs, dtype=np.float64), 0.0)
        else:
            u_desc_elites = np.zeros((0, desc_dim), dtype=np.float64)
        if stage_dir is not None:
            save_archive_stage(
                stage_dir,
                sols,
                descs,
                objs,
                c_bc_np,
                policy_spec,
                fp_archive,
                qd_history={
                    "num_elites": int(sols.shape[0]),
                    "final_coverage": hist.get("final_coverage"),
                    "final_qd_score": hist.get("final_qd_score"),
                    "u_max": hist.get("u_max"),
                    "threshold_min": hist.get("threshold_min"),
                },
                metadata={"task": task, "seed": seed, "uncertainty_source": resolved_uncertainty_source},
                desc_uncertainty=u_desc_elites,
                bc_desc_uncertainty=u_desc_nom,
            )
    if u_desc_nom is None:
        b_nom_upper, u_desc_nom_2d = compute_elite_descriptor_uncertainty(
            wm, calibrator, np.zeros((1, policy_spec.param_dim), dtype=np.float64),
            start_states, policy_spec, h, tensor_desc_fn,
            uncertainty_source=resolved_uncertainty_source, base_policy=nominal_policy, mid_states=mid_states_t,
        )
        u_desc_nom = (u_desc_nom_2d[0] + np.maximum(b_nom_upper[0] - c_bc_np.astype(np.float64), 0.0)).astype(np.float32)
    if u_desc_elites is None:
        if sols.shape[0] > 0:
            b_el_upper, u_desc_el_raw = compute_elite_descriptor_uncertainty(
                wm, calibrator, sols, start_states, policy_spec, h, tensor_desc_fn,
                uncertainty_source=resolved_uncertainty_source, base_policy=prior_policy, mid_states=mid_states_t,
            )
            u_desc_elites = u_desc_el_raw + np.maximum(b_el_upper - np.asarray(descs, dtype=np.float64), 0.0)
        else:
            u_desc_elites = np.zeros((0, desc_dim), dtype=np.float64)
    c_bc_t = torch.as_tensor(c_bc_np, dtype=torch.float32, device=device)
    archive_u_desc_np = (
        np.concatenate([np.asarray(u_desc_nom, dtype=np.float32)[None, :], np.asarray(u_desc_elites, dtype=np.float32)], axis=0)
        if sols.shape[0] > 0
        else np.asarray(u_desc_nom, dtype=np.float32)[None, :]
    )
    archive_u_desc_t = torch.as_tensor(archive_u_desc_np, dtype=torch.float32, device=device)

    # --- Stage 5: Distilled Latent Actor ---
    actor_loaded = (
        None if stage_dir is None else load_actor_stage(stage_dir, fp_actor, device, base_policy=prior_policy)
    )
    if actor_loaded is not None:
        actor, archive_descs_t = actor_loaded
    else:
        actor = LatentActor(
            cfg_seed.world_model.latent_dim,
            desc_dim,
            action_dim,
            cfg_seed.world_model.hidden_dim,
            base_policy=prior_policy,
            residual_scale=policy_spec.residual_scale,
        ).to(device)
        distill_states = torch.as_tensor(
            sample_uniform_states(wm_train_eps, max_states=distill_max_states, rng=np.random.default_rng(seed + 6)),
            dtype=torch.float32,
            device=device,
        )
        if sols.shape[0] > 0:
            distill_archive(
                actor, wm, sols, descs, distill_states, policy_spec, cfg_seed.train, seed=seed, base_policy=prior_policy
            )
            descs_t = torch.as_tensor(descs, dtype=torch.float32, device=device)
            archive_descs_t = torch.cat([c_bc_t.unsqueeze(0), descs_t], dim=0)
        else:
            archive_descs_t = c_bc_t.unsqueeze(0)
        if stage_dir is not None:
            save_actor_stage(
                stage_dir, actor, archive_descs_t, fp_actor, metadata={"task": task, "seed": seed}
            )

    ao_cfg = always_on_cfg or {}
    ao_horizon = int(ao_cfg.get("mppi_horizon", cfg_seed.agent.mppi_horizon))
    ao_samples = int(ao_cfg.get("mppi_samples", cfg_seed.agent.mppi_samples))
    ao_iters = int(ao_cfg.get("mppi_iterations", cfg_seed.agent.mppi_iterations))
    ao_sigma = float(ao_cfg.get("mppi_noise_sigma", cfg_seed.agent.mppi_noise_sigma))
    ao_prior_w = float(ao_cfg.get("mppi_action_prior_weight", cfg_seed.agent.mppi_action_prior_weight))
    ao_blend = float(ao_cfg.get("receding_blend", cfg_seed.agent.mppi_receding_blend))
    ao_stride = int(ao_cfg.get("replan_stride", cfg_seed.agent.s2_replan_stride))

    top_desc = archive_descs_t[0]
    zero_param = np.zeros(policy_spec.param_dim, dtype=np.float32)
    use_bank = bool(cfg_seed.agent.use_explicit_elite_bank and sols.shape[0] > 0)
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
    if use_bank:
        calibqd_agent: DualProcessAgent = MatchedMultiPolicyRouterBaseline(
            wm,
            elites_with_bc,
            descs_with_bc,
            policy_spec,
            calibrator,
            cfg_seed.agent,
            resolved_uncertainty_source,
            nominal_niche=0,
            use_base_on_nominal=True,
            base_policy=prior_policy,
            nominal_policy=nominal_policy,
        )
    else:
        calibqd_agent = DualProcessAgent(
            actor,
            wm,
            calibrator,
            archive_descs_t,
            cfg_seed.agent,
            resolved_uncertainty_source,
            nominal_niche=0,
            use_base_on_nominal=True,
            nominal_policy=nominal_policy,
            archive_desc_uncertainty=archive_u_desc_t,
            tensor_descriptor_fn=tensor_desc_fn,
        )
    if use_stage1_baselines:
        agents: dict[str, Any] = {
            "calibqd": calibqd_agent,
            "bc_base": SingleElitePolicyAgent(wm, zero_param, policy_spec, niche_index=0, base_policy=bc_policy),
            "iql_base": SingleElitePolicyAgent(wm, zero_param, policy_spec, niche_index=0, base_policy=nominal_policy),
            "action_projected_iql": ActionProjectedPolicyAgent(
                wm, nominal_policy, task=task, action_scale=policy_spec.action_scale
            ),
            "direct_takeover": DirectTakeoverBaseline(
                actor, wm, calibrator, archive_descs_t, cfg_seed.agent, resolved_uncertainty_source,
                nominal_niche=0, use_base_on_nominal=True, nominal_policy=nominal_policy,
                archive_desc_uncertainty=archive_u_desc_t, tensor_descriptor_fn=tensor_desc_fn,
            ),
            "constrained_sp_mppi": AlwaysOnMPCBaseline(
                wm,
                top_desc,
                cfg_seed.agent,
                beta_uncertainty=cfg_seed.agent.mppi_beta_uncertainty,
                adapt_residual=False,
                base_policy=nominal_policy,
                warmstart_from_base=True,
                receding_horizon=True,
                mppi_horizon=ao_horizon,
                mppi_samples=ao_samples,
                mppi_iterations=ao_iters,
                mppi_noise_sigma=ao_sigma,
                mppi_action_prior_weight=ao_prior_w,
                receding_blend=ao_blend,
                replan_stride=1,
                tensor_descriptor_fn=tensor_desc_fn,
            ),
        }
        # Behavior-Conditioned IQL (RvS) baseline (cached rvs.pt).
        rvs_pol = None if stage_dir is None else load_rvs_stage(stage_dir, fp_rvs, device)
        if rvs_pol is None:
            rvs_s, rvs_a, rvs_r, rvs_ns, rvs_d, rvs_desc = sample_uniform_transitions_with_descriptors(
                wm_train_eps,
                max_samples=int(p_cfg.get("rvs_max_samples", nom_max_samples)),
                rng=np.random.default_rng(seed + 61),
                horizon=h,
                descriptor_fn=descriptor_fn,
                ignore_timeouts=True,
            )
            rvs_pol, _ = train_rvs_policy(
                wm, rvs_s, rvs_a, rvs_r, rvs_ns, rvs_d, rvs_desc,
                hidden_dim=int(p_cfg.get("rvs_hidden_dim", nom_hidden_dim)),
                num_steps=int(p_cfg.get("rvs_num_steps", 25_000)),
                batch_size=int(p_cfg.get("rvs_batch_size", 256)),
                gamma=gamma,
                expectile=float(p_cfg.get("iql_expectile", 0.7)),
                beta=float(p_cfg.get("iql_beta", 3.0)),
                seed=seed,
            )
            if stage_dir is not None:
                save_rvs_stage(stage_dir, rvs_pol, fp_rvs, metadata={"task": task, "seed": seed})
        agents["rvs_iql"] = RvSPolicyAgent(wm, rvs_pol, nominal_descriptor=c_bc_np)

        # MOBILE / MOPO offline uncertainty-penalized MBRL baseline on shared ValueEnsemble (cached mobile_mopo.pt).
        mopo_pol = None if stage_dir is None else load_mobile_mopo_stage(stage_dir, fp_mobile, device)
        if mopo_pol is None:
            m_s, m_a, m_r, m_ns, m_d = sample_uniform_transitions(
                wm_train_eps,
                max_samples=int(p_cfg.get("mobile_max_samples", nom_max_samples)),
                rng=np.random.default_rng(seed + 71),
                ignore_timeouts=True,
            )
            mopo_pol, _ = train_mobile_mopo_policy(
                wm, m_s, m_a, m_r, m_ns, m_d,
                base_policy=nominal_policy,
                hidden_dim=int(p_cfg.get("mobile_hidden_dim", nom_hidden_dim)),
                num_steps=int(p_cfg.get("mobile_num_steps", 30_000)),
                batch_size=int(p_cfg.get("mobile_batch_size", 256)),
                rollout_horizon=int(p_cfg.get("mobile_rollout_horizon", 5)),
                num_rollout_starts=int(p_cfg.get("mobile_num_rollout_starts", 4096)),
                penalty_coef=float(p_cfg.get("mobile_penalty_coef", 1.0)),
                gamma=gamma,
                seed=seed,
            )
            if stage_dir is not None:
                save_mobile_mopo_stage(stage_dir, mopo_pol, fp_mobile, metadata={"task": task, "seed": seed})
        agents["mobile_mopo"] = SingleElitePolicyAgent(wm, zero_param, policy_spec, niche_index=0, base_policy=mopo_pol)

        # Uncalibrated Offline QD (DCG-ME-style unpenalized CMA-MAE, isolates Pillar 1).
        uncal_arch = None if stage_dir is None else load_archive_stage(stage_dir, fp_archive_uncal, filename_prefix="uncal_")
        if uncal_arch is not None:
            sols_u = uncal_arch["solutions"]
            descs_u = uncal_arch["descriptors"]
            c_bc_u_np = uncal_arch["bc_descriptor"]
        else:
            qd_u, hist_u = evolve_repertoire(
                wm, calibrator, start_states, policy_spec, tensor_desc_fn, qd_cfg_eff, h,
                seed=seed, uncertainty_source=resolved_uncertainty_source, unpenalized=True,
                threshold_min=None, require_state_anchor=wm.state_delta_anchor is not None,
                base_policy=prior_policy, nominal_policy=nominal_policy, mid_states=mid_states_t,
            )
            sols_u, descs_u, objs_u = qd_u.elites()
            if sols_u.shape[0] > 0:
                ord_u = np.argsort(objs_u)[::-1]
                sols_u, descs_u, objs_u = sols_u[ord_u], descs_u[ord_u], objs_u[ord_u]
            c_bc_u_np = np.asarray(hist_u.get("bc_descriptor", c_bc_np), dtype=np.float32).reshape(-1)
            if stage_dir is not None:
                save_archive_stage(
                    stage_dir, sols_u, descs_u, objs_u, c_bc_u_np, policy_spec, fp_archive_uncal,
                    metadata={"task": task, "seed": seed, "unpenalized": True}, filename_prefix="uncal_",
                )
        actor_u_loaded = (
            None if stage_dir is None else load_actor_stage(stage_dir, fp_actor_uncal, device, base_policy=prior_policy, filename_prefix="uncal_")
        )
        if actor_u_loaded is not None:
            actor_u, archive_descs_u_t = actor_u_loaded
        else:
            actor_u = LatentActor(
                cfg_seed.world_model.latent_dim, desc_dim, action_dim, cfg_seed.world_model.hidden_dim,
                base_policy=prior_policy, residual_scale=policy_spec.residual_scale,
            ).to(device)
            distill_states_u = torch.as_tensor(
                sample_uniform_states(wm_train_eps, max_states=distill_max_states, rng=np.random.default_rng(seed + 6)),
                dtype=torch.float32, device=device,
            )
            c_bc_u_t = torch.as_tensor(c_bc_u_np, dtype=torch.float32, device=device)
            if sols_u.shape[0] > 0:
                distill_archive(actor_u, wm, sols_u, descs_u, distill_states_u, policy_spec, cfg_seed.train, seed=seed, base_policy=prior_policy)
                archive_descs_u_t = torch.cat([c_bc_u_t.unsqueeze(0), torch.as_tensor(descs_u, dtype=torch.float32, device=device)], dim=0)
            else:
                archive_descs_u_t = c_bc_u_t.unsqueeze(0)
            if stage_dir is not None:
                save_actor_stage(stage_dir, actor_u, archive_descs_u_t, fp_actor_uncal, metadata={"task": task, "seed": seed}, filename_prefix="uncal_")
        uncal_agent_cfg = replace(cfg_seed.agent, use_conformal_desc_filter=False, ucb_beta_val=0.0)
        agents["uncalibrated_qd"] = DualProcessAgent(
            actor_u, wm, calibrator, archive_descs_u_t, uncal_agent_cfg, resolved_uncertainty_source,
            nominal_niche=0, use_base_on_nominal=True, nominal_policy=nominal_policy,
            tensor_descriptor_fn=tensor_desc_fn,
        )
        reuse_mpr_from_calibqd = False
        reuse_sp_mppi_from_soda = False
    else:
        agents = {
            "calibqd": calibqd_agent,
            "bc_base": SingleElitePolicyAgent(wm, zero_param, policy_spec, niche_index=0, base_policy=nominal_policy),
            "direct_takeover": DirectTakeoverBaseline(
                actor, wm, calibrator, archive_descs_t, cfg_seed.agent, resolved_uncertainty_source,
                nominal_niche=0, use_base_on_nominal=True, nominal_policy=nominal_policy,
                archive_desc_uncertainty=archive_u_desc_t, tensor_descriptor_fn=tensor_desc_fn,
            ),
            "unadapted_oos_mppi": UnadaptedOOSMPPIBaseline(
                actor, wm, calibrator, archive_descs_t, cfg_seed.agent, resolved_uncertainty_source,
                nominal_niche=0, use_base_on_nominal=True, nominal_policy=nominal_policy,
            ),
            "always_on_mpc": AlwaysOnMPCBaseline(
                wm,
                top_desc,
                cfg_seed.agent,
                beta_uncertainty=0.0,
                adapt_residual=False,
                base_policy=nominal_policy,
                warmstart_from_base=True,
                receding_horizon=True,
                mppi_horizon=ao_horizon,
                mppi_samples=ao_samples,
                mppi_iterations=ao_iters,
                mppi_noise_sigma=ao_sigma,
                mppi_action_prior_weight=ao_prior_w,
                receding_blend=ao_blend,
                replan_stride=ao_stride,
                tensor_descriptor_fn=tensor_desc_fn,
            ),
            "soda_mpc_style": AlwaysOnMPCBaseline(
                wm,
                top_desc,
                cfg_seed.agent,
                beta_uncertainty=cfg_seed.agent.mppi_beta_uncertainty,
                adapt_residual=False,
                base_policy=nominal_policy,
                warmstart_from_base=True,
                receding_horizon=True,
                mppi_horizon=ao_horizon,
                mppi_samples=ao_samples,
                mppi_iterations=ao_iters,
                mppi_noise_sigma=ao_sigma,
                mppi_action_prior_weight=ao_prior_w,
                receding_blend=ao_blend,
                replan_stride=ao_stride,
                tensor_descriptor_fn=tensor_desc_fn,
            ),
            "always_on_ra_mppi": AlwaysOnMPCBaseline(
                wm,
                top_desc,
                cfg_seed.agent,
                beta_uncertainty=cfg_seed.agent.mppi_beta_uncertainty,
                adapt_residual=True,
                base_policy=nominal_policy,
                warmstart_from_base=True,
                receding_horizon=True,
                mppi_horizon=ao_horizon,
                mppi_samples=ao_samples,
                mppi_iterations=ao_iters,
                mppi_noise_sigma=ao_sigma,
                mppi_action_prior_weight=ao_prior_w,
                receding_blend=ao_blend,
                replan_stride=ao_stride,
                tensor_descriptor_fn=tensor_desc_fn,
            ),
        }
        reuse_mpr_from_calibqd = bool(include_extended_baselines and use_bank and sols.shape[0] > 0)
        reuse_sp_mppi_from_soda = bool(include_extended_baselines and ao_stride == 1)
        if sols.shape[0] > 0:
            agents["multi_policy_router"] = MultiPolicyRouterBaseline(
                wm, elites_with_bc, descs_with_bc, policy_spec, calibrator, cfg_seed.agent, resolved_uncertainty_source, allow_system2=True, base_policy=prior_policy, nominal_policy=nominal_policy,
            )
            if include_extended_baselines:
                if not reuse_mpr_from_calibqd:
                    agents["mpr_matched"] = MatchedMultiPolicyRouterBaseline(
                        wm,
                        elites_with_bc,
                        descs_with_bc,
                        policy_spec,
                        calibrator,
                        cfg_seed.agent,
                        resolved_uncertainty_source,
                        nominal_niche=0,
                        use_base_on_nominal=True,
                        base_policy=prior_policy,
                        nominal_policy=nominal_policy,
                    )
                if use_bank:
                    agents["calibqd_distilled"] = DualProcessAgent(
                        actor,
                        wm,
                        calibrator,
                        archive_descs_t,
                        cfg_seed.agent,
                        resolved_uncertainty_source,
                        nominal_niche=0,
                        use_base_on_nominal=True,
                        nominal_policy=nominal_policy,
                    )
    if include_extended_baselines and not use_stage1_baselines:
        delta_std = wm.state_delta_anchor.delta_std if wm.state_delta_anchor is not None else None
        agents["calibqd_online_sgd"] = DualProcessAgent(
            actor,
            wm,
            calibrator,
            archive_descs_t,
            cfg_seed.agent,
            resolved_uncertainty_source,
            nominal_niche=0,
            use_base_on_nominal=True,
            nominal_policy=nominal_policy,
            residual_adapter=OnlineSGDDynamicsAdapter(
                state_dim=wm.state_dim,
                action_dim=wm.action_dim,
                buffer_size=cfg_seed.agent.residual_buffer_size,
                min_steps=cfg_seed.agent.residual_min_steps,
                ridge_lambda=cfg_seed.agent.ridge_lambda,
                delta_std=delta_std,
                seed=seed,
            ),
        )
        agents["calibqd_coupled_ridge"] = DualProcessAgent(
            actor,
            wm,
            calibrator,
            archive_descs_t,
            cfg_seed.agent,
            resolved_uncertainty_source,
            nominal_niche=0,
            use_base_on_nominal=True,
            nominal_policy=nominal_policy,
            residual_adapter=CoupledFeatureRidgeAdapter(
                state_dim=wm.state_dim,
                action_dim=wm.action_dim,
                buffer_size=cfg_seed.agent.residual_buffer_size,
                min_steps=cfg_seed.agent.residual_min_steps,
                ridge_lambda=cfg_seed.agent.ridge_lambda,
                delta_std=delta_std,
                seed=seed,
            ),
        )
        if not reuse_sp_mppi_from_soda:
            # Closed-loop stride=1 SP-MPPI comparator prevents open-loop stride-2 strawman collapse.
            agents["sp_mppi_closed_loop"] = AlwaysOnMPCBaseline(
                wm,
                top_desc,
                cfg_seed.agent,
                beta_uncertainty=cfg_seed.agent.mppi_beta_uncertainty,
                adapt_residual=False,
                base_policy=nominal_policy,
                warmstart_from_base=True,
                receding_horizon=True,
                mppi_horizon=ao_horizon,
                mppi_samples=ao_samples,
                mppi_iterations=ao_iters,
                mppi_noise_sigma=ao_sigma,
                mppi_action_prior_weight=ao_prior_w,
                receding_blend=ao_blend,
                replan_stride=1,
            )
        td3_pol = None if stage_dir is None else load_td3bc_stage(stage_dir, fp_td3bc, device)
        if td3_pol is None:
            tr_s, tr_a, tr_r, tr_ns, tr_d = sample_uniform_transitions(
                wm_train_eps, max_samples=nom_max_samples, rng=np.random.default_rng(seed + 41)
            )
            td3_pol, _ = train_td3bc_policy(
                wm,
                torch.as_tensor(tr_s, dtype=torch.float32, device=device),
                torch.as_tensor(tr_a, dtype=torch.float32, device=device),
                torch.as_tensor(tr_r, dtype=torch.float32, device=device),
                torch.as_tensor(tr_ns, dtype=torch.float32, device=device),
                torch.as_tensor(tr_d, dtype=torch.float32, device=device),
                hidden_dim=nom_hidden_dim,
                num_steps=15_000,
                batch_size=nom_batch_size,
                seed=seed,
            )
            if stage_dir is not None:
                save_td3bc_stage(stage_dir, td3_pol, fp_td3bc, metadata={"task": task, "seed": seed})
        agents["td3bc"] = SingleElitePolicyAgent(wm, zero_param, policy_spec, niche_index=0, base_policy=td3_pol)
        agents["calibqd_td3bc"] = DualProcessAgent(
            actor,
            wm,
            calibrator,
            archive_descs_t,
            cfg_seed.agent,
            resolved_uncertainty_source,
            nominal_niche=0,
            use_base_on_nominal=True,
            nominal_policy=td3_pol,
        )

    suite_key = perturbation_suite.strip().lower()
    constraints_suite: tuple[Any, ...] = ()
    if suite_key == "constraints":
        perturbations: tuple[Any, ...] = ()
        constraints_suite = get_task_constraints(task)
    elif suite_key == "dual":
        perturbations = get_task_perturbations(task, suite="all")
        constraints_suite = get_task_constraints(task)
    elif suite_key == "standard":
        # Preserve monkeypatchability of module-level STANDARD_PERTURBATIONS in integration tests.
        perturbations = STANDARD_PERTURBATIONS
    else:
        perturbations = get_task_perturbations(task, suite=perturbation_suite)

    eval_params = inspect.signature(evaluate_agent_in_env).parameters
    supports_warmup = "warmup_steps" in eval_params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in eval_params.values()
    )
    nominal_pert = STANDARD_PERTURBATIONS[0]
    per_method: dict[str, dict[str, Any]] = {}
    for method_name, agent in agents.items():
        # Clear shared world-model graph cache between agents so each controller runs on its own warmed cache.
        wm_cache = getattr(wm, "_eval_graph_cache", None)
        if isinstance(wm_cache, dict):
            wm_cache.clear()
        per_method[method_name] = {}
        for pert in perturbations:
            eval_kwargs: dict[str, Any] = {"gamma": gamma, "env_kwargs": env_kwargs}
            if supports_warmup and max_eval_steps >= 2:
                eval_kwargs["warmup_steps"] = 0 if device.type == "cpu" else min(30, max_eval_steps)
            # Use strictly disjoint per-seed episode RNG offsets (seed * 1000 + 500) so adjacent seeds never overlap.
            summary = evaluate_agent_in_env(
                env_id, agent, pert, eval_episodes, max_eval_steps, seed * 1000 + 500, device,
                **eval_kwargs,
            )
            per_method[method_name][pert.name] = summary.to_dict()
        for c_spec in constraints_suite:
            eval_kwargs_c: dict[str, Any] = {
                "gamma": gamma,
                "env_kwargs": env_kwargs,
                "constraint": c_spec,
                "descriptor_fn": descriptor_fn,
            }
            if supports_warmup and max_eval_steps >= 2:
                eval_kwargs_c["warmup_steps"] = 0 if device.type == "cpu" else min(30, max_eval_steps)
            summary_c = evaluate_agent_in_env(
                env_id, agent, nominal_pert, eval_episodes, max_eval_steps, seed * 1000 + 500, device,
                **eval_kwargs_c,
            )
            per_method[method_name][c_spec.name] = summary_c.to_dict()
    if reuse_mpr_from_calibqd:
        per_method["mpr_matched"] = copy.deepcopy(per_method["calibqd"])
    if reuse_sp_mppi_from_soda:
        per_method["sp_mppi_closed_loop"] = copy.deepcopy(per_method["soda_mpc_style"])

    return {
        "seed": seed,
        "task": task,
        "env_id": env_id,
        "env_kwargs": env_kwargs,
        "perturbation_suite": perturbation_suite,
        "selected_uncertainty_source": resolved_uncertainty_source,
        "methods": per_method,
    }


def aggregate_seed_runs(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate returns across seeds with bootstrapped 95% CIs and paired p-values vs CalibQD."""
    if not seed_runs:
        raise ValueError("seed_runs must be non-empty.")
    method_names = sorted({m for run in seed_runs for m in run["methods"]})
    pert_names = sorted(seed_runs[0]["methods"]["calibqd"])
    summary: dict[str, Any] = {}

    for pert in pert_names:
        summary[pert] = {}
        for method in method_names:
            method_runs = [run["methods"][method][pert] for run in seed_runs if method in run["methods"]]
            paired_calib = [
                run["methods"]["calibqd"][pert]["mean_return"]
                for run in seed_runs
                if method in run["methods"]
            ]
            rets = np.array([m["mean_return"] for m in method_runs], dtype=np.float64)
            lat = np.array([m["mean_step_ms"] for m in method_runs], dtype=np.float64)
            act_lat = np.array([m.get("mean_act_ms", m["mean_step_ms"]) for m in method_runs], dtype=np.float64)
            obs_lat = np.array([m.get("mean_observe_ms", 0.0) for m in method_runs], dtype=np.float64)
            disc_rets = np.array([m["mean_discounted_return"] for m in method_runs], dtype=np.float64)
            s2_rates = np.array([m["s2_rate"] for m in method_runs], dtype=np.float64)
            switch_rates = np.array([m["niche_switch_rate"] for m in method_runs], dtype=np.float64)
            adapted_rates = np.array([m["adapted_rate"] for m in method_runs], dtype=np.float64)
            viol_rates = np.array([m.get("constraint_violation_rate", 0.0) for m in method_runs], dtype=np.float64)
            fwr_vals = [m["feasibility_weighted_return"] for m in method_runs if m.get("feasibility_weighted_return") is not None]
            cret_vals = [m["constrained_return"] for m in method_runs if m.get("constrained_return") is not None]
            mean_r, lo_r, hi_r = bootstrap_ci(rets, seed=42)
            p_val = (
                1.0
                if method == "calibqd"
                else paired_permutation_pvalue(np.asarray(paired_calib, dtype=np.float64), rets, seed=42)
            )
            summary[pert][method] = {
                "num_seeds": int(rets.size),
                "return_mean": mean_r,
                "return_ci95": [lo_r, hi_r],
                "mean_step_ms": float(np.mean(lat)),
                "mean_act_ms": float(np.mean(act_lat)),
                "mean_observe_ms": float(np.mean(obs_lat)),
                "p_value_vs_calibqd": p_val,
                "discounted_return_mean": float(np.mean(disc_rets)),
                "s2_rate_mean": float(np.mean(s2_rates)),
                "niche_switch_rate_mean": float(np.mean(switch_rates)),
                "adapted_rate_mean": float(np.mean(adapted_rates)),
                "constraint_violation_rate_mean": float(np.mean(viol_rates)),
                "feasibility_weighted_return_mean": (
                    float(np.mean(np.asarray(fwr_vals, dtype=np.float64))) if fwr_vals else None
                ),
                "constrained_return_mean": (
                    float(np.mean(np.asarray(cret_vals, dtype=np.float64))) if cret_vals else None
                ),
            }
    return summary


def main(argv: list[str] | None = None) -> int:
    apply_torch_thread_env()
    parser = argparse.ArgumentParser(description="Run multi-seed CalibQD benchmark experiments.")
    parser.add_argument("--config", type=Path, default=Path("configs/positive_eval_locked.json"))
    parser.add_argument("--task", type=str, default="walker2d", choices=sorted(DEFAULT_TASK_DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--uncertainty-source", type=str, default="rms", choices=["auto", "value", "state_delta", "max", "rms"])
    parser.add_argument(
        "--perturbation-suite",
        type=str,
        default="full",
        choices=["standard", "moderate", "faults", "all", "full", "constraints", "dual"],
    )
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--max-eval-steps", type=int, default=1000)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/benchmarks_heldout"))
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Root directory for per-seed DAG stage checkpoints (defaults to <output_dir>/<task>/checkpoints).",
    )
    parser.add_argument(
        "--no-stage-cache",
        action="store_true",
        help="Disable reading and writing per-seed intermediate stage checkpoints.",
    )
    parser.add_argument(
        "--dataset-cache-dir",
        type=Path,
        default=None,
        help="Optional directory for validated uncompressed .npz Minari episode disk cache.",
    )
    parser.add_argument(
        "--include-extended-baselines",
        action="store_true",
        help="Also evaluate matched explicit-elite, OnlineSGD, CoupledRidge, closed-loop SP-MPPI, and TD3+BC baselines.",
    )
    args = parser.parse_args(argv)

    cfg_bytes = args.config.read_bytes()
    config_sha256 = hashlib.sha256(cfg_bytes).hexdigest()
    raw_cfg = json.loads(cfg_bytes.decode("utf-8"))
    cfg = CalibQDConfig.from_json(args.config)
    splits_cfg = raw_cfg.get("splits", {"train_frac": 0.80, "cal_frac": 0.15})
    datasets_map: dict[str, list[str]] = raw_cfg.get("datasets", {})
    dataset_ids = datasets_map.get(args.task, DEFAULT_TASK_DATASETS[args.task])
    out_dir = args.output_dir / args.task
    out_dir.mkdir(parents=True, exist_ok=True)
    effective_ckpt_root = args.checkpoint_dir if args.checkpoint_dir is not None else (out_dir / "checkpoints")
    cfg.to_json(out_dir / "config.json")
    effective_meta = {
        "config_sha256": config_sha256,
        "config": cfg.to_dict(),
        "task": args.task,
        "dataset_ids": dataset_ids,
        "splits": splits_cfg,
        "training_priors": raw_cfg.get("training_priors"),
        "always_on_baseline": raw_cfg.get("always_on_baseline"),
        "uncertainty_source": args.uncertainty_source,
        "perturbation_suite": args.perturbation_suite,
        "cli_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    _atomic_write_json(out_dir / "effective_config.json", effective_meta, sanitize=True)

    runs: list[dict[str, Any]] = []
    for seed in args.seeds:
        seed_meta = _sanitize_json(
            {
                "task": args.task,
                "seed": seed,
                "config_sha256": config_sha256,
                "config": cfg.to_dict(),
                "training_priors": raw_cfg.get("training_priors"),
                "always_on_baseline": raw_cfg.get("always_on_baseline"),
                "include_extended_baselines": bool(args.include_extended_baselines),
                "uncertainty_source": args.uncertainty_source,
                "perturbation_suite": args.perturbation_suite,
                "eval_episodes": args.eval_episodes,
                "max_eval_steps": args.max_eval_steps,
                "max_episodes": args.max_episodes,
                "dataset_ids": dataset_ids,
                "splits": dict(splits_cfg),
            }
        )
        seed_file = out_dir / f"seed_{seed}.json"
        cached_run: dict[str, Any] | None = None
        if args.resume and seed_file.is_file():
            try:
                cached = json.loads(seed_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                cached = None
            if (
                isinstance(cached, Mapping)
                and isinstance(cached.get("methods"), Mapping)
                and all(k in cached and _sanitize_json(cached[k]) == expected for k, expected in seed_meta.items())
            ):
                cached_run = {
                    "seed": cached["seed"],
                    "task": cached["task"],
                    "env_id": cached.get("env_id"),
                    "env_kwargs": cached.get("env_kwargs", {}),
                    "methods": cached["methods"],
                }

        if cached_run is not None:
            runs.append(cached_run)
            continue

        run_kwargs: dict[str, Any] = {"max_episodes": args.max_episodes}
        run_params = inspect.signature(run_single_seed).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in run_params.values())
        if args.perturbation_suite != "standard" and (has_var_kw or "perturbation_suite" in run_params):
            run_kwargs["perturbation_suite"] = args.perturbation_suite
        if not args.no_stage_cache and (has_var_kw or "checkpoint_dir" in run_params):
            run_kwargs["checkpoint_dir"] = effective_ckpt_root / f"seed_{seed}"
        if not args.no_stage_cache and (has_var_kw or "world_model_mirror_path" in run_params):
            run_kwargs["world_model_mirror_path"] = out_dir / f"seed_{seed}_world_model.pt"
        if args.dataset_cache_dir is not None and (has_var_kw or "dataset_cache_dir" in run_params):
            run_kwargs["dataset_cache_dir"] = args.dataset_cache_dir
        if "training_priors" in raw_cfg and (has_var_kw or "priors_cfg" in run_params):
            run_kwargs["priors_cfg"] = raw_cfg["training_priors"]
        if "always_on_baseline" in raw_cfg and (has_var_kw or "always_on_cfg" in run_params):
            run_kwargs["always_on_cfg"] = raw_cfg["always_on_baseline"]
        if args.include_extended_baselines and (has_var_kw or "include_extended_baselines" in run_params):
            run_kwargs["include_extended_baselines"] = True

        run_result = run_single_seed(
            args.task,
            dataset_ids,
            cfg,
            splits_cfg,
            seed,
            args.eval_episodes,
            args.max_eval_steps,
            args.uncertainty_source,
            **run_kwargs,
        )
        seed_payload = {**run_result, **seed_meta}
        _atomic_write_json(seed_file, seed_payload, sanitize=True)
        runs.append(run_result)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    aggregated = aggregate_seed_runs(runs)
    payload = {
        "task": args.task,
        "config_sha256": config_sha256,
        "seeds": args.seeds,
        "perturbation_suite": args.perturbation_suite,
        "aggregated": aggregated,
        "seed_runs": runs,
    }
    _atomic_write_json(out_dir / "results.json", payload, sanitize=True)
    print(json.dumps({"task": args.task, "output": str(out_dir / "results.json")}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
