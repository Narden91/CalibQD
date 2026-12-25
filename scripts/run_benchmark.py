"""Reproducible multi-seed benchmark runner comparing CalibQD against matched baselines."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from calibqd import (
    STANDARD_PERTURBATIONS,
    AlwaysOnMPCBaseline,
    CalibQDConfig,
    DirectTakeoverBaseline,
    DualProcessAgent,
    FastHorizonSampler,
    LatentActor,
    MultiPolicyRouterBaseline,
    PolicySpec,
    SingleElitePolicyAgent,
    UnadaptedOOSMPPIBaseline,
    ValueEnsemble,
    bootstrap_ci,
    compute_bc_descriptor,
    distill_archive,
    evaluate_agent_in_env,
    evolve_repertoire,
    fit_calibrators,
    get_task_hooks,
    get_tensor_descriptor_fn,
    load_minari_episodes,
    paired_permutation_pvalue,
    resolve_device,
    sample_initial_states,
    sample_uniform_state_actions,
    sample_uniform_states,
    set_seed,
    split_episodes,
    train_base_bc_policy,
    train_world_model,
)
from calibqd.checkpoints import (
    load_actor_stage,
    load_archive_stage,
    load_calibrators_stage,
    load_priors_stage,
    load_world_model_stage,
    save_actor_stage,
    save_archive_stage,
    save_calibrators_stage,
    save_priors_stage,
    save_world_model_stage,
    stage_fingerprint,
)
from calibqd.datasets import filter_top_return_episodes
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
) -> dict[str, Any]:
    """Train CalibQD and matched baselines on identical splits and evaluate across physics shifts."""
    cfg_seed = replace(cfg, seed=seed)
    set_seed(seed)
    device = resolve_device(cfg_seed.train.device)
    descriptor_fn, _ = get_task_hooks(task)
    tensor_desc_fn = get_tensor_descriptor_fn(task)
    h, gamma = cfg_seed.world_model.horizon, cfg_seed.world_model.gamma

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
    n_val = max(1, round(_WM_VAL_FRAC * len(split.train)))
    perm = rng.permutation(len(split.train))
    wm_val_eps = [split.train[int(i)] for i in perm[:n_val]]
    wm_train_eps = [split.train[int(i)] for i in perm[n_val:]]

    sample_ep = episodes[0]
    state_dim = int(sample_ep.states.shape[1])
    action_dim = int(sample_ep.actions.shape[1])
    desc_dim = int(sample_ep.descriptor.shape[0])
    aux_dim = int(sample_ep.aux_targets.shape[1])

    stage_dir = None if checkpoint_dir is None else Path(checkpoint_dir)
    fp_data = stage_fingerprint(
        {
            "stage": "data",
            "task": task,
            "dataset_ids": list(dataset_ids),
            "max_episodes": max_episodes,
            "min_episode_length": h,
            "gamma": gamma,
            "splits": {"train_frac": train_frac, "cal_frac": cal_frac, "wm_val_frac": _WM_VAL_FRAC},
            "seed": seed,
        }
    )

    # --- Stage 2: World Model ---
    fp_wm = stage_fingerprint(
        {
            "stage": "world_model",
            "upstream": fp_data,
            "world_model": asdict(cfg_seed.world_model),
            "train_wm": {
                "batch_size": cfg_seed.train.batch_size,
                "epochs": cfg_seed.train.epochs,
                "steps_per_epoch": cfg_seed.train.steps_per_epoch,
                "lr": cfg_seed.train.lr,
                "weight_decay": cfg_seed.train.weight_decay,
                "grad_clip": cfg_seed.train.grad_clip,
                "val_batches": cfg_seed.train.val_batches,
                "patience": cfg_seed.train.patience,
            },
            "train_sampler_seed": seed + 1,
            "val_sampler_seed": seed + 2,
            "wm_train_seed": seed,
        }
    )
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
    fp_cal = stage_fingerprint(
        {
            "stage": "calibrators",
            "upstream": fp_wm,
            "conformal": asdict(cfg_seed.conformal),
            "cal_rng_seed": seed + 3,
            "sources": list(cal_sources),
        }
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
        )
        if stage_dir is not None:
            save_calibrators_stage(
                stage_dir, calibrators, fp_cal, metadata={"task": task, "seed": seed, "sources": list(cal_sources)}
            )
    if uncertainty_source not in calibrators:
        raise ValueError(
            f"uncertainty_source={uncertainty_source!r} requires world_model.state_delta_anchor."
        )
    calibrator = calibrators[uncertainty_source]

    # --- Stage 3b: Decoupled BC Priors (pi_nom + pi_prior) ---
    fp_priors = stage_fingerprint(
        {
            "stage": "priors",
            "upstream": fp_wm,
            "nom_top_quantile": _NOM_BC_TOP_QUANTILE,
            "nom_max_samples": _NOM_BC_MAX_SAMPLES,
            "nom_sample_seed": seed + 7,
            "nom_hidden_dim": _NOM_BC_HIDDEN_DIM,
            "nom_epochs": _NOM_BC_EPOCHS,
            "nom_batch_size": _NOM_BC_BATCH_SIZE,
            "nom_train_seed": seed,
            "nom_use_raw_state": True,
            "prior_max_samples": _PRIOR_BC_MAX_SAMPLES,
            "prior_sample_seed": seed + 17,
            "prior_hidden_dim": _PRIOR_BC_HIDDEN_DIM,
            "prior_epochs": _PRIOR_BC_EPOCHS,
            "prior_batch_size": _PRIOR_BC_BATCH_SIZE,
            "prior_train_seed": seed + 1,
            "prior_use_raw_state": False,
        }
    )
    priors_loaded = None if stage_dir is None else load_priors_stage(stage_dir, fp_priors, device)
    if priors_loaded is not None:
        nominal_policy, prior_policy = priors_loaded
    else:
        bc_eps = filter_top_return_episodes(wm_train_eps, top_quantile=_NOM_BC_TOP_QUANTILE)
        bc_s_np, bc_a_np = sample_uniform_state_actions(
            bc_eps, max_samples=_NOM_BC_MAX_SAMPLES, rng=np.random.default_rng(seed + 7)
        )
        nominal_policy, _ = train_base_bc_policy(
            wm,
            torch.as_tensor(bc_s_np, dtype=torch.float32, device=device),
            torch.as_tensor(bc_a_np, dtype=torch.float32, device=device),
            hidden_dim=_NOM_BC_HIDDEN_DIM,
            epochs=_NOM_BC_EPOCHS,
            batch_size=_NOM_BC_BATCH_SIZE,
            seed=seed,
            use_raw_state=True,
        )
        prior_s_np, prior_a_np = sample_uniform_state_actions(
            wm_train_eps, max_samples=_PRIOR_BC_MAX_SAMPLES, rng=np.random.default_rng(seed + 17)
        )
        prior_policy, _ = train_base_bc_policy(
            wm,
            torch.as_tensor(prior_s_np, dtype=torch.float32, device=device),
            torch.as_tensor(prior_a_np, dtype=torch.float32, device=device),
            hidden_dim=_PRIOR_BC_HIDDEN_DIM,
            epochs=_PRIOR_BC_EPOCHS,
            batch_size=_PRIOR_BC_BATCH_SIZE,
            seed=seed + 1,
            use_raw_state=False,
        )
        if stage_dir is not None:
            save_priors_stage(
                stage_dir, nominal_policy, prior_policy, fp_priors, metadata={"task": task, "seed": seed}
            )

    # --- Stage 4: QD Archive ---
    residual_scale = float(getattr(cfg_seed.qd, "residual_scale", 0.5))
    policy_spec = PolicySpec(
        cfg_seed.world_model.latent_dim,
        _POLICY_HIDDEN_DIM,
        action_dim,
        action_scale=_POLICY_ACTION_SCALE,
        residual_scale=residual_scale,
    )
    fp_archive = stage_fingerprint(
        {
            "stage": "archive",
            "upstream_wm": fp_wm,
            "upstream_cal": fp_cal,
            "upstream_priors": fp_priors,
            "uncertainty_source": uncertainty_source,
            "qd": asdict(cfg_seed.qd),
            "horizon": h,
            "start_states_count": _QD_START_STATES_COUNT,
            "start_states_seed": seed + 8,
            "policy_spec": asdict(policy_spec),
            "qd_seed": seed,
            "unpenalized": False,
            "threshold_min": None,
            "require_state_anchor": wm.state_delta_anchor is not None,
            "mid_states": None,
        }
    )
    archive_loaded = None if stage_dir is None else load_archive_stage(stage_dir, fp_archive)
    if archive_loaded is not None:
        sols = archive_loaded["solutions"]
        descs = archive_loaded["descriptors"]
        objs = archive_loaded["objectives"]
        c_bc_np = archive_loaded["bc_descriptor"]
    else:
        start_states = torch.as_tensor(
            sample_initial_states(wm_train_eps, count=_QD_START_STATES_COUNT, rng=np.random.default_rng(seed + 8)),
            dtype=torch.float32,
            device=device,
        )
        qd, hist = evolve_repertoire(
            wm,
            calibrator,
            start_states,
            policy_spec,
            tensor_desc_fn,
            cfg_seed.qd,
            h,
            seed=seed,
            uncertainty_source=uncertainty_source,
            unpenalized=False,
            threshold_min=None,
            require_state_anchor=wm.state_delta_anchor is not None,
            base_policy=prior_policy,
            nominal_policy=nominal_policy,
            mid_states=None,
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
                uncertainty_source=uncertainty_source,
                base_policy=nominal_policy,
            )
        c_bc_np = np.asarray(raw_c_bc, dtype=np.float32).reshape(-1)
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
                metadata={"task": task, "seed": seed, "uncertainty_source": uncertainty_source},
            )
    c_bc_t = torch.as_tensor(c_bc_np, dtype=torch.float32, device=device)

    # --- Stage 5: Distilled Latent Actor ---
    fp_actor = stage_fingerprint(
        {
            "stage": "actor",
            "upstream_archive": fp_archive,
            "upstream_priors": fp_priors,
            "actor_hidden_dim": cfg_seed.world_model.hidden_dim,
            "residual_scale": policy_spec.residual_scale,
            "distill_max_states": _DISTILL_MAX_STATES,
            "distill_sample_seed": seed + 6,
            "distill_train_seed": seed,
            "train_distill": {
                "distill_epochs": cfg_seed.train.distill_epochs,
                "distill_steps_per_epoch": cfg_seed.train.distill_steps_per_epoch,
                "distill_batch_size": cfg_seed.train.distill_batch_size,
                "distill_lr": cfg_seed.train.distill_lr,
                "weight_decay": cfg_seed.train.weight_decay,
                "grad_clip": cfg_seed.train.grad_clip,
                "val_batches": cfg_seed.train.val_batches,
            },
        }
    )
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
            sample_uniform_states(wm_train_eps, max_states=_DISTILL_MAX_STATES, rng=np.random.default_rng(seed + 6)),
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

    top_desc = archive_descs_t[0]
    zero_param = np.zeros(policy_spec.param_dim, dtype=np.float32)
    agents: dict[str, Any] = {
        "calibqd": DualProcessAgent(
            actor, wm, calibrator, archive_descs_t, cfg_seed.agent, uncertainty_source,
            nominal_niche=0, use_base_on_nominal=True, nominal_policy=nominal_policy,
        ),
        "bc_base": SingleElitePolicyAgent(wm, zero_param, policy_spec, niche_index=0, base_policy=nominal_policy),
        "direct_takeover": DirectTakeoverBaseline(
            actor, wm, calibrator, archive_descs_t, cfg_seed.agent, uncertainty_source,
            nominal_niche=0, use_base_on_nominal=True, nominal_policy=nominal_policy,
        ),
        "unadapted_oos_mppi": UnadaptedOOSMPPIBaseline(
            actor, wm, calibrator, archive_descs_t, cfg_seed.agent, uncertainty_source,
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
            mppi_horizon=5,
            mppi_samples=64,
            mppi_iterations=2,
            mppi_noise_sigma=0.12,
            mppi_action_prior_weight=35.0,
            receding_blend=0.25,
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
            mppi_horizon=5,
            mppi_samples=64,
            mppi_iterations=2,
            mppi_noise_sigma=0.12,
            mppi_action_prior_weight=35.0,
            receding_blend=0.25,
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
            mppi_horizon=5,
            mppi_samples=64,
            mppi_iterations=2,
            mppi_noise_sigma=0.12,
            mppi_action_prior_weight=35.0,
            receding_blend=0.25,
        ),
    }
    if sols.shape[0] > 0:
        elites_with_bc = np.concatenate([zero_param[None, :], np.asarray(sols, dtype=np.float32)], axis=0)
        descs_with_bc = np.concatenate([c_bc_np[None, :], np.asarray(descs, dtype=np.float32)], axis=0)
        agents["multi_policy_router"] = MultiPolicyRouterBaseline(
            wm, elites_with_bc, descs_with_bc, policy_spec, calibrator, cfg_seed.agent, uncertainty_source, allow_system2=True, base_policy=prior_policy, nominal_policy=nominal_policy,
        )

    perturbations = get_task_perturbations(task, suite=perturbation_suite)
    if perturbation_suite.strip().lower() == "standard":
        # Preserve monkeypatchability of module-level STANDARD_PERTURBATIONS in integration tests.
        perturbations = STANDARD_PERTURBATIONS

    per_method: dict[str, dict[str, Any]] = {}
    for method_name, agent in agents.items():
        per_method[method_name] = {}
        for pert in perturbations:
            summary = evaluate_agent_in_env(
                env_id, agent, pert, eval_episodes, max_eval_steps, seed + 500, device,
                gamma=gamma, env_kwargs=env_kwargs,
            )
            per_method[method_name][pert.name] = summary.to_dict()

    return {
        "seed": seed,
        "task": task,
        "env_id": env_id,
        "env_kwargs": env_kwargs,
        "perturbation_suite": perturbation_suite,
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
            disc_rets = np.array([m["mean_discounted_return"] for m in method_runs], dtype=np.float64)
            s2_rates = np.array([m["s2_rate"] for m in method_runs], dtype=np.float64)
            switch_rates = np.array([m["niche_switch_rate"] for m in method_runs], dtype=np.float64)
            adapted_rates = np.array([m["adapted_rate"] for m in method_runs], dtype=np.float64)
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
                "p_value_vs_calibqd": p_val,
                "discounted_return_mean": float(np.mean(disc_rets)),
                "s2_rate_mean": float(np.mean(s2_rates)),
                "niche_switch_rate_mean": float(np.mean(switch_rates)),
                "adapted_rate_mean": float(np.mean(adapted_rates)),
            }
    return summary


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert non-finite floats to None for strict JSON serialization."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Mapping):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run multi-seed CalibQD benchmark experiments.")
    parser.add_argument("--config", type=Path, default=Path("configs/walker2d_validation.json"))
    parser.add_argument("--task", type=str, default="walker2d", choices=sorted(DEFAULT_TASK_DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--uncertainty-source", type=str, default="rms", choices=["value", "state_delta", "max", "rms"])
    parser.add_argument("--perturbation-suite", type=str, default="standard", choices=["standard", "faults", "all"])
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--max-eval-steps", type=int, default=1000)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/benchmarks"))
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
    args = parser.parse_args(argv)

    raw_cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cfg = CalibQDConfig.from_json(args.config)
    splits_cfg = raw_cfg.get("splits", {"train_frac": 0.80, "cal_frac": 0.15})
    datasets_map: dict[str, list[str]] = raw_cfg.get("datasets", {})
    dataset_ids = datasets_map.get(args.task, DEFAULT_TASK_DATASETS[args.task])
    out_dir = args.output_dir / args.task
    out_dir.mkdir(parents=True, exist_ok=True)
    effective_ckpt_root = args.checkpoint_dir if args.checkpoint_dir is not None else (out_dir / "checkpoints")
    cfg.to_json(out_dir / "config.json")
    effective_meta = {
        "config": cfg.to_dict(),
        "task": args.task,
        "dataset_ids": dataset_ids,
        "splits": splits_cfg,
        "uncertainty_source": args.uncertainty_source,
        "perturbation_suite": args.perturbation_suite,
        "cli_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (out_dir / "effective_config.json").write_text(
        json.dumps(_sanitize_json(effective_meta), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    runs: list[dict[str, Any]] = []
    for seed in args.seeds:
        seed_meta = _sanitize_json(
            {
                "task": args.task,
                "seed": seed,
                "config": cfg.to_dict(),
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
        if args.perturbation_suite != "standard":
            run_kwargs["perturbation_suite"] = args.perturbation_suite
        run_params = inspect.signature(run_single_seed).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in run_params.values())
        if not args.no_stage_cache and (has_var_kw or "checkpoint_dir" in run_params):
            run_kwargs["checkpoint_dir"] = effective_ckpt_root / f"seed_{seed}"
        if not args.no_stage_cache and (has_var_kw or "world_model_mirror_path" in run_params):
            run_kwargs["world_model_mirror_path"] = out_dir / f"seed_{seed}_world_model.pt"
        if args.dataset_cache_dir is not None and (has_var_kw or "dataset_cache_dir" in run_params):
            run_kwargs["dataset_cache_dir"] = args.dataset_cache_dir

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
        seed_file.write_text(
            json.dumps(_sanitize_json(seed_payload), indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        runs.append(run_result)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    aggregated = aggregate_seed_runs(runs)
    payload = {
        "task": args.task,
        "seeds": args.seeds,
        "perturbation_suite": args.perturbation_suite,
        "aggregated": aggregated,
        "seed_runs": runs,
    }
    (out_dir / "results.json").write_text(
        json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"task": args.task, "output": str(out_dir / "results.json")}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
