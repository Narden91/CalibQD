"""Reproducible multi-seed benchmark runner comparing CalibQD against matched baselines."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from dataclasses import replace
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
) -> dict[str, Any]:
    """Train CalibQD and matched baselines on identical splits and evaluate across physics shifts."""
    cfg_seed = replace(cfg, seed=seed)
    set_seed(seed)
    device = resolve_device(cfg_seed.train.device)
    descriptor_fn, _ = get_task_hooks(task)
    tensor_desc_fn = get_tensor_descriptor_fn(task)
    h, gamma = cfg_seed.world_model.horizon, cfg_seed.world_model.gamma

    episodes, env_id, env_kwargs = load_minari_episodes(
        dataset_ids=dataset_ids,
        task=task,
        gamma=gamma,
        max_episodes=max_episodes,
        min_episode_length=h,
    )
    split = split_episodes(
        episodes,
        train_frac=float(splits_cfg.get("train_frac", 0.80)),
        cal_frac=float(splits_cfg.get("cal_frac", 0.15)),
        seed=seed,
    )
    if len(split.train) < 2:
        raise ValueError(
            f"split.train must contain at least 2 episodes to carve wm_val and wm_train, got {len(split.train)}."
        )

    rng = np.random.default_rng(seed)
    n_val = max(1, round(0.10 * len(split.train)))
    perm = rng.permutation(len(split.train))
    wm_val_eps = [split.train[int(i)] for i in perm[:n_val]]
    wm_train_eps = [split.train[int(i)] for i in perm[n_val:]]

    sample_ep = episodes[0]
    state_dim = int(sample_ep.states.shape[1])
    action_dim = int(sample_ep.actions.shape[1])
    desc_dim = int(sample_ep.descriptor.shape[0])
    aux_dim = int(sample_ep.aux_targets.shape[1])

    wm = ValueEnsemble(state_dim, action_dim, desc_dim, aux_dim=aux_dim, config=cfg_seed.world_model).to(device)
    wm.fit_normalizers(wm_train_eps)

    train_sampler = FastHorizonSampler(
        wm_train_eps, horizon=h, device=device, tensor_descriptor_fn=tensor_desc_fn, seed=seed + 1, gamma=gamma
    )
    val_sampler = FastHorizonSampler(
        wm_val_eps, horizon=h, device=device, tensor_descriptor_fn=tensor_desc_fn, seed=seed + 2, gamma=gamma
    )
    train_world_model(wm, train_sampler.sample, val_sampler.sample, cfg_seed.train, seed=seed, device=device)

    calibrators = fit_calibrators(
        wm,
        split.cal,
        cfg_seed,
        np.random.default_rng(seed + 3),
        device,
        descriptor_fn,
        sources=(uncertainty_source,),
    )
    if uncertainty_source not in calibrators:
        raise ValueError(
            f"uncertainty_source={uncertainty_source!r} requires world_model.state_delta_anchor."
        )
    calibrator = calibrators[uncertainty_source]

    bc_s_np, bc_a_np = sample_uniform_state_actions(
        wm_train_eps, max_samples=50_000, rng=np.random.default_rng(seed + 7)
    )
    base_policy, _ = train_base_bc_policy(
        wm,
        torch.as_tensor(bc_s_np, dtype=torch.float32, device=device),
        torch.as_tensor(bc_a_np, dtype=torch.float32, device=device),
        epochs=20,
        batch_size=512,
        seed=seed,
    )

    start_states = torch.as_tensor(
        sample_initial_states(wm_train_eps, count=4, rng=np.random.default_rng(seed + 8)),
        dtype=torch.float32,
        device=device,
    )
    policy_spec = PolicySpec(cfg_seed.world_model.latent_dim, 8, action_dim, action_scale=1.0, residual_scale=0.5)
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
        base_policy=base_policy,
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
            base_policy=base_policy,
        )
    c_bc_np = np.asarray(raw_c_bc, dtype=np.float32).reshape(-1)
    c_bc_t = torch.as_tensor(c_bc_np, dtype=torch.float32, device=device)

    actor = LatentActor(
        cfg_seed.world_model.latent_dim,
        desc_dim,
        action_dim,
        cfg_seed.world_model.hidden_dim,
        base_policy=base_policy,
        residual_scale=policy_spec.residual_scale,
    ).to(device)
    distill_states = torch.as_tensor(
        sample_uniform_states(wm_train_eps, max_states=20_000, rng=np.random.default_rng(seed + 6)),
        dtype=torch.float32,
        device=device,
    )
    if sols.shape[0] > 0:
        distill_archive(actor, wm, sols, descs, distill_states, policy_spec, cfg_seed.train, seed=seed, base_policy=base_policy)
        descs_t = torch.as_tensor(descs, dtype=torch.float32, device=device)
        archive_descs_t = torch.cat([c_bc_t.unsqueeze(0), descs_t], dim=0)
    else:
        archive_descs_t = c_bc_t.unsqueeze(0)

    top_desc = archive_descs_t[0]
    zero_param = np.zeros(policy_spec.param_dim, dtype=np.float32)
    agents: dict[str, Any] = {
        "calibqd": DualProcessAgent(
            actor, wm, calibrator, archive_descs_t, cfg_seed.agent, uncertainty_source,
            nominal_niche=0, use_base_on_nominal=True,
        ),
        "bc_base": SingleElitePolicyAgent(wm, zero_param, policy_spec, niche_index=0, base_policy=base_policy),
        "direct_takeover": DirectTakeoverBaseline(
            actor, wm, calibrator, archive_descs_t, cfg_seed.agent, uncertainty_source,
            nominal_niche=0, use_base_on_nominal=True,
        ),
        "unadapted_oos_mppi": UnadaptedOOSMPPIBaseline(
            actor, wm, calibrator, archive_descs_t, cfg_seed.agent, uncertainty_source,
            nominal_niche=0, use_base_on_nominal=True,
        ),
        "always_on_mpc": AlwaysOnMPCBaseline(wm, top_desc, cfg_seed.agent, beta_uncertainty=0.0, adapt_residual=False),
        "soda_mpc_style": AlwaysOnMPCBaseline(wm, top_desc, cfg_seed.agent, beta_uncertainty=cfg_seed.agent.mppi_beta_uncertainty, adapt_residual=False),
        "always_on_ra_mppi": AlwaysOnMPCBaseline(wm, top_desc, cfg_seed.agent, beta_uncertainty=cfg_seed.agent.mppi_beta_uncertainty, adapt_residual=True),
    }
    if sols.shape[0] > 0:
        elites_with_bc = np.concatenate([zero_param[None, :], np.asarray(sols, dtype=np.float32)], axis=0)
        descs_with_bc = np.concatenate([c_bc_np[None, :], np.asarray(descs, dtype=np.float32)], axis=0)
        agents["multi_policy_router"] = MultiPolicyRouterBaseline(
            wm, elites_with_bc, descs_with_bc, policy_spec, calibrator, cfg_seed.agent, uncertainty_source, allow_system2=True, base_policy=base_policy,
        )

    per_method: dict[str, dict[str, Any]] = {}
    for method_name, agent in agents.items():
        per_method[method_name] = {}
        for pert in STANDARD_PERTURBATIONS:
            summary = evaluate_agent_in_env(
                env_id, agent, pert, eval_episodes, max_eval_steps, seed + 500, device,
                gamma=gamma, env_kwargs=env_kwargs,
            )
            per_method[method_name][pert.name] = summary.to_dict()

    return {"seed": seed, "task": task, "env_id": env_id, "env_kwargs": env_kwargs, "methods": per_method}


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
    parser.add_argument("--uncertainty-source", type=str, default="max", choices=["value", "state_delta", "max"])
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--max-eval-steps", type=int, default=1000)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/benchmarks"))
    args = parser.parse_args(argv)

    raw_cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cfg = CalibQDConfig.from_json(args.config)
    splits_cfg = raw_cfg.get("splits", {"train_frac": 0.80, "cal_frac": 0.15})
    datasets_map: dict[str, list[str]] = raw_cfg.get("datasets", {})
    dataset_ids = datasets_map.get(args.task, DEFAULT_TASK_DATASETS[args.task])
    out_dir = args.output_dir / args.task
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_json(out_dir / "config.json")
    effective_meta = {
        "config": cfg.to_dict(),
        "task": args.task,
        "dataset_ids": dataset_ids,
        "splits": splits_cfg,
        "uncertainty_source": args.uncertainty_source,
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

        run_result = run_single_seed(
            args.task,
            dataset_ids,
            cfg,
            splits_cfg,
            seed,
            args.eval_episodes,
            args.max_eval_steps,
            args.uncertainty_source,
            max_episodes=args.max_episodes,
        )
        seed_payload = {**run_result, **seed_meta}
        seed_file.write_text(
            json.dumps(_sanitize_json(seed_payload), indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        runs.append(run_result)
    aggregated = aggregate_seed_runs(runs)
    payload = {"task": args.task, "seeds": args.seeds, "aggregated": aggregated, "seed_runs": runs}
    (out_dir / "results.json").write_text(
        json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"task": args.task, "output": str(out_dir / "results.json")}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
