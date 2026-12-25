"""Single-seed validation suite for CalibQD on multi-policy Minari MuJoCo tasks."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from calibqd import (
    CalibQDConfig,
    DirectTakeoverBaseline,
    DualProcessAgent,
    DynamicsPerturbation,
    Episode,
    FastHorizonSampler,
    LatentActor,
    MondrianEnsembleCalibrator,
    PolicySpec,
    SingleElitePolicyAgent,
    UnadaptedOOSMPPIBaseline,
    ValueEnsemble,
    compute_bc_descriptor,
    compute_bootstrapped_td_targets,
    distill_archive,
    evaluate_agent_in_env,
    evaluate_policies_imagined_return,
    evaluate_uncertainty_ranking,
    evolve_repertoire,
    fit_calibrators,
    flatten_observation,
    get_task_hooks,
    get_tensor_descriptor_fn,
    load_minari_episodes,
    make_perturbed_env,
    resolve_device,
    sample_calibration_slices,
    sample_initial_states,
    sample_uniform_state_actions,
    sample_uniform_states,
    save_checkpoint,
    set_seed,
    split_episodes,
    train_base_bc_policy,
    train_world_model,
)
from calibqd.datasets import filter_top_return_episodes


def _collect_env_probe_slices(
    env_id: str,
    perturbation: DynamicsPerturbation,
    horizon: int,
    num_slices: int,
    seed: int,
    device: torch.device,
    descriptor_fn: Any,
    env_kwargs: Mapping[str, Any] | None = None,
    policy_agent: Any | None = None,
    rollout_steps: int = 120,
) -> dict[str, torch.Tensor]:
    """Collect one random w-step slice per real rollout to match offline mid-episode coverage."""
    if num_slices < 1:
        raise ValueError(f"num_slices must be >= 1, got {num_slices}.")
    env = make_perturbed_env(env_id, perturbation, seed=seed, env_kwargs=env_kwargs)
    slice_rng = np.random.default_rng(seed)
    states_list: list[np.ndarray] = []
    actions_list: list[np.ndarray] = []
    rewards_list: list[np.ndarray] = []
    descs_list: list[np.ndarray] = []
    ep_seed = seed
    max_attempts = max(num_slices * 20, 500)
    attempts = 0
    max_rollout = max(horizon, int(rollout_steps))
    try:
        while len(states_list) < num_slices and attempts < max_attempts:
            attempts += 1
            obs, _ = env.reset(seed=ep_seed)
            ep_seed += 1
            if policy_agent is not None:
                policy_agent.reset_episode()
            cur_s = flatten_observation(obs)
            s_seq = [cur_s]
            a_seq: list[np.ndarray] = []
            r_seq: list[float] = []
            for _ in range(max_rollout):
                prev_s = cur_s
                if policy_agent is None:
                    act = np.asarray(env.action_space.sample(), dtype=np.float32)
                    act_t = torch.as_tensor(act, dtype=torch.float32, device=device)
                else:
                    s_tensor = torch.as_tensor(prev_s, dtype=torch.float32, device=device)
                    act_t, _ = policy_agent.act(s_tensor)
                    act = act_t.detach().cpu().numpy().astype(np.float32)
                next_obs, reward, terminated, truncated, _ = env.step(act)
                cur_s = flatten_observation(next_obs)
                if policy_agent is not None:
                    policy_agent.observe_transition(
                        torch.as_tensor(prev_s, dtype=torch.float32, device=device),
                        act_t,
                        float(reward),
                        torch.as_tensor(cur_s, dtype=torch.float32, device=device),
                    )
                s_seq.append(cur_s)
                a_seq.append(act)
                r_seq.append(float(reward))
                if terminated or truncated:
                    break
            if len(a_seq) >= horizon:
                max_t0 = len(a_seq) - horizon
                t0 = int(slice_rng.integers(0, max_t0 + 1)) if max_t0 > 0 else 0
                s_arr = np.asarray(s_seq[t0 : t0 + horizon + 1], dtype=np.float32)
                a_arr = np.asarray(a_seq[t0 : t0 + horizon], dtype=np.float32)
                r_arr = np.asarray(r_seq[t0 : t0 + horizon], dtype=np.float32)
                states_list.append(s_arr)
                actions_list.append(a_arr)
                rewards_list.append(r_arr)
                descs_list.append(descriptor_fn(s_arr, a_arr))
    finally:
        env.close()

    if not states_list:
        raise RuntimeError(
            f"Failed to collect any {horizon}-step probe slices in {env_id} ({perturbation.name}) "
            f"after {attempts} attempts."
        )
    return {
        "states": torch.as_tensor(np.stack(states_list, axis=0), dtype=torch.float32, device=device),
        "actions": torch.as_tensor(np.stack(actions_list, axis=0), dtype=torch.float32, device=device),
        "rewards": torch.as_tensor(np.stack(rewards_list, axis=0), dtype=torch.float32, device=device),
        "descriptors": torch.as_tensor(np.stack(descs_list, axis=0), dtype=torch.float32, device=device),
    }


def _concat_slices(parts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    keys = ("states", "actions", "rewards", "descriptors")
    return {k: torch.cat([part[k] for part in parts], dim=0) for k in keys}


def _select_diverse_elite_indices(
    descriptors: np.ndarray,
    objectives: np.ndarray,
    count: int,
    anchor_idx: int | None = None,
) -> list[int]:
    """Greedily pick farthest-point descriptor representatives strictly from offline archive coords."""
    n = int(descriptors.shape[0])
    if n == 0 or count <= 0:
        return []
    first = int(np.argmax(objectives)) if anchor_idx is None else int(anchor_idx)
    selected = [first]
    target = min(count, n)
    if target == 1:
        return selected

    min_dists = np.linalg.norm(descriptors - descriptors[first : first + 1], axis=1)
    min_dists[first] = -1.0
    while len(selected) < target:
        nxt = int(np.argmax(min_dists))
        if min_dists[nxt] < 0.0:
            break
        selected.append(nxt)
        d_new = np.linalg.norm(descriptors - descriptors[nxt : nxt + 1], axis=1)
        min_dists = np.minimum(min_dists, d_new)
        min_dists[nxt] = -1.0
    return selected


def _evaluate_elites_paired(
    env_id: str,
    env_kwargs: Mapping[str, Any],
    world_model: ValueEnsemble,
    solutions: np.ndarray,
    archive_objectives: np.ndarray,
    policy_spec: PolicySpec,
    tensor_desc_fn: Any,
    horizon: int,
    gamma: float,
    perturbation: DynamicsPerturbation,
    top_k: int,
    eval_episodes: int,
    max_steps: int,
    seed: int,
    device: torch.device,
    base_policy: Any | None = None,
    elite_indices: list[int] | None = None,
) -> list[dict[str, float]]:
    """Evaluate chosen elites in MuJoCo and compare unpenalized J_hat_gamma(s_0) vs G_real_gamma."""
    if solutions.shape[0] == 0:
        return []
    order = (
        elite_indices
        if elite_indices is not None
        else [int(i) for i in np.argsort(archive_objectives)[::-1][: min(top_k, solutions.shape[0])]]
    )
    records: list[dict[str, float]] = []
    for rank_idx, elite_idx in enumerate(order):
        agent = SingleElitePolicyAgent(
            world_model=world_model,
            policy_param=solutions[elite_idx],
            policy_spec=policy_spec,
            niche_index=int(elite_idx),
            base_policy=base_policy,
        )
        summary = evaluate_agent_in_env(
            env_id=env_id,
            agent=agent,
            perturbation=perturbation,
            num_episodes=eval_episodes,
            max_steps=max_steps,
            seed=seed + rank_idx * 100,
            device=device,
            gamma=gamma,
            env_kwargs=env_kwargs,
        )
        init_states = torch.as_tensor(
            np.stack(summary.initial_states, axis=0), dtype=torch.float32, device=device
        )
        imagined_gamma = float(
            evaluate_policies_imagined_return(
                world_model=world_model,
                solutions=solutions[elite_idx : elite_idx + 1],
                start_states=init_states,
                policy_spec=policy_spec,
                horizon=horizon,
                descriptor_fn=tensor_desc_fn,
                gamma=gamma,
                require_state_anchor=world_model.state_delta_anchor is not None,
                base_policy=base_policy,
            )[0]
        )
        records.append(
            {
                "elite_idx": int(elite_idx),
                "archive_obj": float(archive_objectives[elite_idx]),
                "imagined_discounted_return": imagined_gamma,
                "real_discounted_return": float(summary.mean_discounted_return),
                "real_mean_return": float(summary.mean_return),
                "real_std_return": float(summary.std_return),
                "abs_discounted_gap": float(abs(imagined_gamma - summary.mean_discounted_return)),
            }
        )
    return records


def _train_and_calibrate(
    task: str,
    wm_train_eps: list[Episode],
    wm_val_eps: list[Episode],
    cal_eps: list[Episode],
    cfg: CalibQDConfig,
    tensor_desc_fn: Any,
    descriptor_fn: Any,
    device: torch.device,
    output_dir: Path,
    t_start: float,
) -> tuple[ValueEnsemble, dict[str, list[float]], dict[str, MondrianEnsembleCalibrator], dict[str, float], str]:
    """Train ValueEnsemble, fit offline Mondrian calibrators, and pick uncertainty source on wm_val."""
    sample_ep = wm_train_eps[0]
    world_model = ValueEnsemble(
        state_dim=int(sample_ep.states.shape[1]),
        action_dim=int(sample_ep.actions.shape[1]),
        desc_dim=int(sample_ep.descriptor.shape[0]),
        aux_dim=int(sample_ep.aux_targets.shape[1]),
        config=cfg.world_model,
    ).to(device)
    world_model.fit_normalizers(wm_train_eps)

    h, w, gamma = cfg.world_model.horizon, cfg.world_model.online_window, cfg.world_model.gamma
    train_sampler = FastHorizonSampler(
        wm_train_eps, horizon=h, device=device, tensor_descriptor_fn=tensor_desc_fn, seed=cfg.seed + 1, gamma=gamma
    )
    val_sampler = FastHorizonSampler(
        wm_val_eps, horizon=h, device=device, tensor_descriptor_fn=tensor_desc_fn, seed=cfg.seed + 2, gamma=gamma
    )
    history = train_world_model(
        world_model=world_model,
        sample_train_batch=train_sampler.sample,
        sample_val_batch=val_sampler.sample,
        train_cfg=cfg.train,
        seed=cfg.seed,
        device=device,
    )
    del train_sampler, val_sampler
    save_checkpoint(world_model, output_dir / f"{task}_world_model.pt")
    print(
        f"[{task}] World model trained in {time.perf_counter() - t_start:.1f}s "
        f"(val_wm={history['val_wm_total'][-1]:.4f})",
        flush=True,
    )

    calibrators = fit_calibrators(
        world_model,
        cal_eps,
        cfg,
        np.random.default_rng(cfg.seed + 3),
        device,
        descriptor_fn,
        val_episodes=wm_val_eps,
        use_mc_targets_for_horizon=True,
    )
    val_slices_w = sample_calibration_slices(
        wm_val_eps,
        horizon=w,
        rng=np.random.default_rng(cfg.seed + 5),
        device=device,
        descriptor_fn=descriptor_fn,
        gamma=gamma,
    )
    val_td_w = compute_bootstrapped_td_targets(world_model, val_slices_w, gamma)
    val_rho_by_source: dict[str, float] = {}
    for src, cal in calibrators.items():
        val_eval = evaluate_uncertainty_ranking(
            world_model,
            cal,
            horizon=w,
            slices=val_slices_w,
            gamma=gamma,
            uncertainty_source=src,
            precomputed_td=val_td_w,
        )
        rho_val = val_eval["spearman_rho"][src]
        val_rho_by_source[src] = float(rho_val) if rho_val is not None else -1.0

    if not val_rho_by_source:
        raise ValueError("No calibrators were fitted; val_rho_by_source is empty.")
    selected_source = max(val_rho_by_source, key=lambda k: val_rho_by_source[k])
    return world_model, history, calibrators, val_rho_by_source, selected_source


def _evaluate_calibration_and_probes(
    task: str,
    env_id: str,
    env_kwargs: Mapping[str, Any],
    world_model: ValueEnsemble,
    calibrators: dict[str, MondrianEnsembleCalibrator],
    selected_source: str,
    test_eps: list[Episode],
    bc_agent: SingleElitePolicyAgent,
    cfg: CalibQDConfig,
    descriptor_fn: Any,
    probe_slices: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Measure offline Mondrian coverage on split.test and Spearman ranking across ID + OOS probes."""
    if probe_slices < 1:
        raise ValueError(f"probe_slices must be >= 1, got {probe_slices}.")
    w, gamma = cfg.world_model.online_window, cfg.world_model.gamma
    test_slices_w = sample_calibration_slices(
        test_eps,
        horizon=w,
        rng=np.random.default_rng(cfg.seed + 4),
        device=device,
        descriptor_fn=descriptor_fn,
        gamma=gamma,
    )
    random_slices_w = _collect_env_probe_slices(
        env_id, DynamicsPerturbation("nominal"), w, probe_slices, cfg.seed + 10, device, descriptor_fn, env_kwargs
    )
    shifted_slices = max(1, probe_slices // 2)
    shifted_mass_slices_w = _collect_env_probe_slices(
        env_id,
        DynamicsPerturbation("mass_1.5x", mass_scale=1.5),
        w,
        shifted_slices,
        cfg.seed + 20,
        device,
        descriptor_fn,
        env_kwargs,
        policy_agent=bc_agent,
    )
    shifted_act_slices_w = _collect_env_probe_slices(
        env_id,
        DynamicsPerturbation("actuator_0.7x", actuator_gain=0.7),
        w,
        shifted_slices,
        cfg.seed + 30,
        device,
        descriptor_fn,
        env_kwargs,
        policy_agent=bc_agent,
    )
    combined_probe = _concat_slices([test_slices_w, random_slices_w, shifted_mass_slices_w, shifted_act_slices_w])

    test_td_w = compute_bootstrapped_td_targets(world_model, test_slices_w, gamma)
    probe_td_w = compute_bootstrapped_td_targets(world_model, combined_probe, gamma)
    offline_test_eval: dict[str, Any] = {}
    combined_probe_rho: dict[str, float] = {}
    for src, cal in calibrators.items():
        offline_test_eval[src] = evaluate_uncertainty_ranking(
            world_model,
            cal,
            horizon=w,
            slices=test_slices_w,
            gamma=gamma,
            uncertainty_source=src,
            precomputed_td=test_td_w,
        )
        probe_eval = evaluate_uncertainty_ranking(
            world_model,
            cal,
            horizon=w,
            slices=combined_probe,
            gamma=gamma,
            uncertainty_source=src,
            precomputed_td=probe_td_w,
        )
        rho_probe = probe_eval["spearman_rho"][src]
        combined_probe_rho[src] = float(rho_probe) if rho_probe is not None else 0.0

    min_cov = float(offline_test_eval[selected_source]["mondrian_min_stratum_coverage"])
    print(f"[{task}] Calibrated ({selected_source}): min_cov={min_cov:.3f}, probe_rho={combined_probe_rho}", flush=True)
    return offline_test_eval, combined_probe_rho


def _evaluate_archive_and_niches(
    task: str,
    env_id: str,
    env_kwargs: Mapping[str, Any],
    world_model: ValueEnsemble,
    calibrator: MondrianEnsembleCalibrator,
    selected_source: str,
    wm_train_eps: list[Episode],
    policy_spec: PolicySpec,
    base_policy: Any,
    tensor_desc_fn: Any,
    cfg: CalibQDConfig,
    thresholds: Mapping[str, float],
    top_elites_eval: int,
    eval_episodes: int,
    max_eval_steps: int,
    device: torch.device,
    nominal_policy: Any | None = None,
) -> dict[str, Any]:
    """Run penalized vs unpenalized CMA-MAE, compute elite return gaps, and count shifted winners."""
    h, gamma = cfg.world_model.horizon, cfg.world_model.gamma
    start_states = torch.as_tensor(
        sample_initial_states(wm_train_eps, count=4, rng=np.random.default_rng(cfg.seed + 8)),
        dtype=torch.float32,
        device=device,
    )

    qd_pen, hist_pen = evolve_repertoire(
        world_model=world_model,
        calibrator=calibrator,
        start_states=start_states,
        policy_spec=policy_spec,
        descriptor_fn=tensor_desc_fn,
        qd_cfg=cfg.qd,
        horizon=h,
        seed=cfg.seed,
        uncertainty_source=selected_source,
        unpenalized=False,
        threshold_min=None,
        require_state_anchor=world_model.state_delta_anchor is not None,
        base_policy=base_policy,
        nominal_policy=nominal_policy,
        mid_states=None,
    )
    qd_unpen, hist_unpen = evolve_repertoire(
        world_model=world_model,
        calibrator=calibrator,
        start_states=start_states,
        policy_spec=policy_spec,
        descriptor_fn=tensor_desc_fn,
        qd_cfg=cfg.qd,
        horizon=h,
        seed=cfg.seed,
        uncertainty_source=selected_source,
        unpenalized=True,
        threshold_min=None,
        require_state_anchor=world_model.state_delta_anchor is not None,
        base_policy=base_policy,
        nominal_policy=nominal_policy,
        mid_states=None,
    )

    sol_pen, desc_pen, obj_pen = qd_pen.elites()
    sol_unpen, _, obj_unpen = qd_unpen.elites()
    if sol_pen.shape[0] > 0:
        sort_idx = np.argsort(obj_pen)[::-1]
        sol_pen, desc_pen, obj_pen = sol_pen[sort_idx], desc_pen[sort_idx], obj_pen[sort_idx]

    archive_fill = float(qd_pen.result_archive.stats.coverage)
    unpen_fill = float(qd_unpen.result_archive.stats.coverage)
    print(
        f"[{task}] QD done: pen_fill={archive_fill:.3f} ({sol_pen.shape[0]} elites), "
        f"unpen_fill={unpen_fill:.3f} ({sol_unpen.shape[0]} elites)",
        flush=True,
    )

    nominal_pert = DynamicsPerturbation("nominal")
    shift_pert = DynamicsPerturbation("mass_1.5x_act_0.7x", mass_scale=1.5, actuator_gain=0.7)
    pen_nom_records = _evaluate_elites_paired(
        env_id, env_kwargs, world_model, sol_pen, obj_pen, policy_spec, tensor_desc_fn, h, gamma,
        nominal_pert, top_elites_eval, eval_episodes, max_eval_steps, cfg.seed + 100, device, base_policy=base_policy,
    )
    unpen_nom_records = _evaluate_elites_paired(
        env_id, env_kwargs, world_model, sol_unpen, obj_unpen, policy_spec, tensor_desc_fn, h, gamma,
        nominal_pert, top_elites_eval, eval_episodes, max_eval_steps, cfg.seed + 100, device, base_policy=base_policy,
    )
    pen_gap = float(np.mean([r["abs_discounted_gap"] for r in pen_nom_records])) if pen_nom_records else None
    unpen_gap = float(np.mean([r["abs_discounted_gap"] for r in unpen_nom_records])) if unpen_nom_records else None
    gap_reduction = (
        (unpen_gap - pen_gap) / max(unpen_gap, 1e-8)
        if pen_gap is not None and unpen_gap is not None and np.isfinite(pen_gap) and np.isfinite(unpen_gap)
        else 0.0
    )

    winning_niches = 0
    nominal_top1_shifted = 0.0
    if pen_nom_records and sol_pen.shape[0] > 0:
        nom_top1_idx = max(pen_nom_records, key=lambda r: r["real_mean_return"])["elite_idx"]
        diverse_indices = _select_diverse_elite_indices(
            desc_pen, obj_pen, count=top_elites_eval, anchor_idx=int(nom_top1_idx)
        )
        pen_shift_records = _evaluate_elites_paired(
            env_id, env_kwargs, world_model, sol_pen, obj_pen, policy_spec, tensor_desc_fn, h, gamma,
            shift_pert, top_elites_eval, eval_episodes, max_eval_steps, cfg.seed + 300, device,
            base_policy=base_policy, elite_indices=diverse_indices,
        )
        shift_by_idx = {r["elite_idx"]: r["real_mean_return"] for r in pen_shift_records}
        nominal_top1_shifted = shift_by_idx.get(nom_top1_idx, pen_shift_records[0]["real_mean_return"])
        min_gain = float(thresholds.get("min_niche_return_gain", 0.15))
        threshold_ret = nominal_top1_shifted + min_gain * max(abs(nominal_top1_shifted), 1.0)
        winning_niches = sum(
            1 for idx, ret in shift_by_idx.items() if idx != nom_top1_idx and ret >= threshold_ret
        )

    raw_c_bc = hist_pen.get("bc_descriptor")
    if raw_c_bc is None:
        raw_c_bc = compute_bc_descriptor(
            world_model=world_model,
            calibrator=calibrator,
            start_states=start_states,
            policy_spec=policy_spec,
            descriptor_fn=tensor_desc_fn,
            horizon=h,
            uncertainty_source=selected_source,
            base_policy=base_policy,
        )
    bc_descriptor = np.asarray(raw_c_bc, dtype=np.float32).reshape(-1)

    return {
        "sol_pen": sol_pen,
        "desc_pen": desc_pen,
        "bc_descriptor": bc_descriptor,
        "archive_fill": archive_fill,
        "unpen_fill": unpen_fill,
        "unpen_elites": int(sol_unpen.shape[0]),
        "pen_gap": pen_gap,
        "unpen_gap": unpen_gap,
        "gap_reduction": float(gap_reduction),
        "nominal_top1_shifted": float(nominal_top1_shifted),
        "winning_niches": int(winning_niches),
        "hist_pen": hist_pen,
        "hist_unpen": hist_unpen,
    }


def run_task_validation(
    task: str,
    dataset_ids: list[str],
    cfg: CalibQDConfig,
    splits_cfg: Mapping[str, float],
    thresholds: Mapping[str, float],
    output_dir: Path,
    *,
    probe_slices: int = 120,
    top_elites_eval: int = 15,
    eval_episodes: int = 3,
    ra_mppi_episodes: int = 5,
    max_eval_steps: int = 1000,
    max_episodes: int | None = None,
) -> dict[str, Any]:
    """Run all 4 validation criteria for one multi-policy Minari task."""
    t_start = time.perf_counter()
    set_seed(cfg.seed)
    device = resolve_device(cfg.train.device)
    descriptor_fn, _ = get_task_hooks(task)
    tensor_desc_fn = get_tensor_descriptor_fn(task)
    h, gamma = cfg.world_model.horizon, cfg.world_model.gamma

    episodes, env_id, env_kwargs = load_minari_episodes(
        dataset_ids=dataset_ids,
        task=task,
        gamma=gamma,
        max_episodes=max_episodes,
        min_episode_length=h,
    )
    print(f"[{task}] Loaded {len(episodes)} episodes (env={env_id}, kwargs={env_kwargs})", flush=True)
    split = split_episodes(
        episodes,
        train_frac=float(splits_cfg.get("train_frac", 0.80)),
        cal_frac=float(splits_cfg.get("cal_frac", 0.15)),
        seed=cfg.seed,
    )
    if len(split.train) < 2:
        raise ValueError(
            f"split.train must contain at least 2 episodes to carve wm_val and wm_train, got {len(split.train)}."
        )

    # Carve 10% of train as wm_val so split.cal and split.test remain untouched during model/source selection.
    rng = np.random.default_rng(cfg.seed)
    n_val = max(1, round(0.10 * len(split.train)))
    train_perm = rng.permutation(len(split.train))
    wm_val_eps = [split.train[int(i)] for i in train_perm[:n_val]]
    wm_train_eps = [split.train[int(i)] for i in train_perm[n_val:]]

    world_model, history, calibrators, val_rho_by_source, selected_source = _train_and_calibrate(
        task, wm_train_eps, wm_val_eps, split.cal, cfg, tensor_desc_fn, descriptor_fn, device, output_dir, t_start
    )
    selected_calibrator = calibrators[selected_source]

    bc_eps = filter_top_return_episodes(wm_train_eps, top_quantile=0.30)
    bc_s_np, bc_a_np = sample_uniform_state_actions(
        bc_eps, max_samples=100_000, rng=np.random.default_rng(cfg.seed + 7)
    )
    nominal_policy, bc_hist = train_base_bc_policy(
        world_model=world_model,
        states=torch.as_tensor(bc_s_np, dtype=torch.float32, device=device),
        actions=torch.as_tensor(bc_a_np, dtype=torch.float32, device=device),
        hidden_dim=256,
        action_scale=1.0,
        epochs=30,
        batch_size=512,
        seed=cfg.seed,
        use_raw_state=True,
    )
    prior_s_np, prior_a_np = sample_uniform_state_actions(
        wm_train_eps, max_samples=50_000, rng=np.random.default_rng(cfg.seed + 17)
    )
    prior_policy, _ = train_base_bc_policy(
        world_model=world_model,
        states=torch.as_tensor(prior_s_np, dtype=torch.float32, device=device),
        actions=torch.as_tensor(prior_a_np, dtype=torch.float32, device=device),
        hidden_dim=128,
        action_scale=1.0,
        epochs=20,
        batch_size=512,
        seed=cfg.seed + 1,
        use_raw_state=False,
    )
    policy_spec = PolicySpec(
        latent_dim=cfg.world_model.latent_dim,
        hidden_dim=8,
        action_dim=world_model.action_dim,
        action_scale=1.0,
        residual_scale=0.5,
    )
    zero_param = np.zeros(policy_spec.param_dim, dtype=np.float32)
    bc_agent = SingleElitePolicyAgent(world_model, zero_param, policy_spec, niche_index=0, base_policy=nominal_policy)
    print(f"[{task}] Offline BC base policy trained (val_mse={bc_hist['val_mse'][-1]:.4f})", flush=True)

    offline_test_eval, combined_probe_rho = _evaluate_calibration_and_probes(
        task, env_id, env_kwargs, world_model, calibrators, selected_source, split.test,
        bc_agent, cfg, descriptor_fn, probe_slices, device,
    )
    selected_probe_rho = float(combined_probe_rho[selected_source])
    selected_min_stratum_cov = float(offline_test_eval[selected_source]["mondrian_min_stratum_coverage"])

    qd_res = _evaluate_archive_and_niches(
        task, env_id, env_kwargs, world_model, selected_calibrator, selected_source, wm_train_eps,
        policy_spec, prior_policy, tensor_desc_fn, cfg, thresholds, top_elites_eval, eval_episodes, max_eval_steps, device,
        nominal_policy=nominal_policy,
    )
    sol_pen, desc_pen = qd_res["sol_pen"], qd_res["desc_pen"]

    actor = LatentActor(
        latent_dim=cfg.world_model.latent_dim,
        desc_dim=world_model.desc_dim,
        action_dim=world_model.action_dim,
        hidden_dim=cfg.world_model.hidden_dim,
        base_policy=prior_policy,
        residual_scale=policy_spec.residual_scale,
    ).to(device)
    distill_states = torch.as_tensor(
        sample_uniform_states(wm_train_eps, max_states=20_000, rng=np.random.default_rng(cfg.seed + 6)),
        dtype=torch.float32,
        device=device,
    )
    raw_c_bc = qd_res.get("hist_pen", {}).get("bc_descriptor")
    if raw_c_bc is None:
        bc_start_states = torch.as_tensor(
            sample_initial_states(wm_train_eps, count=4, rng=np.random.default_rng(cfg.seed + 8)),
            dtype=torch.float32,
            device=device,
        )
        raw_c_bc = compute_bc_descriptor(
            world_model=world_model,
            calibrator=selected_calibrator,
            start_states=bc_start_states,
            policy_spec=policy_spec,
            descriptor_fn=tensor_desc_fn,
            horizon=h,
            uncertainty_source=selected_source,
            base_policy=nominal_policy,
        )
    c_bc_t = torch.as_tensor(raw_c_bc, dtype=torch.float32, device=device).reshape(-1)

    distill_hist: dict[str, list[float]] = {"train_mse": [], "val_mse": []}
    if sol_pen.shape[0] > 0:
        distill_hist = distill_archive(
            actor=actor,
            world_model=world_model,
            elite_solutions=sol_pen,
            elite_descriptors=desc_pen,
            states=distill_states,
            policy_spec=policy_spec,
            train_cfg=cfg.train,
            seed=cfg.seed,
            base_policy=prior_policy,
        )
        descs_t = torch.as_tensor(desc_pen, dtype=torch.float32, device=device)
        archive_descs_t = torch.cat([c_bc_t.unsqueeze(0), descs_t], dim=0)
    else:
        archive_descs_t = c_bc_t.unsqueeze(0)

    nominal_pert = DynamicsPerturbation("nominal")
    shift_pert = DynamicsPerturbation("mass_1.5x_act_0.7x", mass_scale=1.5, actuator_gain=0.7)
    severe_pert = DynamicsPerturbation("mass_2.0x", mass_scale=2.0)

    bc_nom_summary = evaluate_agent_in_env(
        env_id, bc_agent, nominal_pert, eval_episodes, max_eval_steps, cfg.seed + 500, device,
        gamma=gamma, env_kwargs=env_kwargs,
    )
    bc_shift_summary = evaluate_agent_in_env(
        env_id, bc_agent, shift_pert, eval_episodes, max_eval_steps, cfg.seed + 500, device,
        gamma=gamma, env_kwargs=env_kwargs,
    )

    severe_agent_cfg = replace(cfg.agent, allow_niche_switch=False)
    ra_agent = DualProcessAgent(
        actor,
        world_model,
        selected_calibrator,
        archive_descs_t,
        severe_agent_cfg,
        selected_source,
        nominal_niche=0,
        use_base_on_nominal=True,
        nominal_policy=nominal_policy,
    )
    unadapted_agent = UnadaptedOOSMPPIBaseline(
        actor,
        world_model,
        selected_calibrator,
        archive_descs_t,
        severe_agent_cfg,
        selected_source,
        nominal_niche=0,
        use_base_on_nominal=True,
        nominal_policy=nominal_policy,
    )
    ra_summary = evaluate_agent_in_env(
        env_id, ra_agent, severe_pert, ra_mppi_episodes, max_eval_steps, cfg.seed + 400, device,
        gamma=gamma, env_kwargs=env_kwargs,
    )
    unadapted_summary = evaluate_agent_in_env(
        env_id, unadapted_agent, severe_pert, ra_mppi_episodes, max_eval_steps, cfg.seed + 400, device,
        gamma=gamma, env_kwargs=env_kwargs,
    )
    ra_gain = (ra_summary.mean_return - unadapted_summary.mean_return) / max(abs(unadapted_summary.mean_return), 1.0)

    full_agent = DualProcessAgent(
        actor,
        world_model,
        selected_calibrator,
        archive_descs_t,
        cfg.agent,
        selected_source,
        nominal_niche=0,
        use_base_on_nominal=True,
        nominal_policy=nominal_policy,
    )
    full_nom_summary = evaluate_agent_in_env(
        env_id, full_agent, nominal_pert, eval_episodes, max_eval_steps, cfg.seed + 500, device,
        gamma=gamma, env_kwargs=env_kwargs,
    )
    full_shift_summary = evaluate_agent_in_env(
        env_id, full_agent, shift_pert, eval_episodes, max_eval_steps, cfg.seed + 500, device,
        gamma=gamma, env_kwargs=env_kwargs,
    )
    direct_agent = DirectTakeoverBaseline(
        actor,
        world_model,
        selected_calibrator,
        archive_descs_t,
        cfg.agent,
        selected_source,
        nominal_niche=0,
        use_base_on_nominal=True,
        nominal_policy=nominal_policy,
    )
    direct_shift_summary = evaluate_agent_in_env(
        env_id, direct_agent, shift_pert, eval_episodes, max_eval_steps, cfg.seed + 500, device,
        gamma=gamma, env_kwargs=env_kwargs,
    )

    checks = {
        "criterion_1_calibration_and_ranking": bool(
            selected_min_stratum_cov >= thresholds.get("min_stratum_coverage", 0.89)
            and selected_probe_rho >= thresholds.get("min_spearman_rho", 0.72)
        ),
        "criterion_2_archive_quality": bool(
            qd_res["archive_fill"] >= thresholds.get("min_archive_fill", 0.25)
            and qd_res["gap_reduction"] >= thresholds.get("min_elite_gap_reduction", 0.35)
        ),
        "criterion_3_shifted_niche_value": bool(
            qd_res["winning_niches"] >= int(thresholds.get("min_shifted_winning_niches", 3))
        ),
        "criterion_4_ra_mppi_recovery": bool(
            ra_gain >= thresholds.get("min_ra_mppi_gain", 0.15)
            and ra_summary.mean_step_ms <= thresholds.get("max_ra_mppi_ms", 25.0)
        ),
    }

    hist_pen, hist_unpen = qd_res["hist_pen"], qd_res["hist_unpen"]
    return {
        "task": task,
        "env_id": env_id,
        "env_kwargs": env_kwargs,
        "dataset_ids": dataset_ids,
        "num_episodes": {"train": len(split.train), "cal": len(split.cal), "test": len(split.test)},
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "selected_uncertainty_source": selected_source,
        "val_spearman_rho": val_rho_by_source,
        "combined_probe_spearman_rho": combined_probe_rho,
        "offline_test_eval": offline_test_eval,
        "world_model_final_val_loss": history["val_wm_total"][-1] if history.get("val_wm_total") else None,
        "bc_base_final_val_mse": bc_hist["val_mse"][-1] if bc_hist.get("val_mse") else None,
        "bc_base_nominal": bc_nom_summary.to_dict(),
        "bc_base_shifted": bc_shift_summary.to_dict(),
        "distill_final_val_mse": distill_hist["val_mse"][-1] if distill_hist.get("val_mse") else None,
        "qd_penalized_fill": qd_res["archive_fill"],
        "qd_unpenalized_fill": qd_res["unpen_fill"],
        "qd_penalized_elites": int(sol_pen.shape[0]),
        "qd_unpenalized_elites": qd_res["unpen_elites"],
        "penalized_elite_discounted_gap": qd_res["pen_gap"],
        "unpenalized_elite_discounted_gap": qd_res["unpen_gap"],
        "elite_gap_reduction": qd_res["gap_reduction"],
        "nominal_top1_shifted_return": qd_res["nominal_top1_shifted"],
        "shifted_winning_niches": qd_res["winning_niches"],
        "ra_mppi_severe": ra_summary.to_dict(),
        "unadapted_mppi_severe": unadapted_summary.to_dict(),
        "ra_mppi_relative_gain": float(ra_gain),
        "full_calibqd_nominal": full_nom_summary.to_dict(),
        "full_calibqd_shifted": full_shift_summary.to_dict(),
        "direct_takeover_shifted": direct_shift_summary.to_dict(),
        "checks": checks,
        "verdict": "GO" if all(checks.values()) else "NO_GO",
        "qd_history_tail": {
            "penalized_final_coverage": hist_pen["coverage"][-1] if hist_pen.get("coverage") else 0.0,
            "unpenalized_final_coverage": hist_unpen["coverage"][-1] if hist_unpen.get("coverage") else 0.0,
        },
    }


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
    parser = argparse.ArgumentParser(description="Run single-seed CalibQD validation suite.")
    parser.add_argument("--config", type=Path, default=Path("configs/walker2d_validation.json"))
    parser.add_argument("--tasks", nargs="+", default=["walker2d"])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/validation"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--qd-iters", type=int, default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--ra-mppi-episodes", type=int, default=5)
    parser.add_argument("--max-eval-steps", type=int, default=1000)
    parser.add_argument("--probe-slices", type=int, default=120)
    args = parser.parse_args(argv)

    raw_cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cfg = CalibQDConfig.from_json(args.config)
    if args.epochs is not None:
        cfg = replace(cfg, train=replace(cfg.train, epochs=args.epochs))
    if args.qd_iters is not None:
        cfg = replace(cfg, qd=replace(cfg.qd, iterations=args.qd_iters))

    thresholds: dict[str, float] = raw_cfg.get("validation_thresholds", {})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    effective_meta = {
        "config": cfg.to_dict(),
        "tasks": args.tasks,
        "datasets": raw_cfg.get("datasets", {}),
        "splits": raw_cfg.get("splits", {"train_frac": 0.80, "cal_frac": 0.15}),
        "thresholds": thresholds,
        "cli_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (args.output_dir / "effective_config.json").write_text(
        json.dumps(_sanitize_json(effective_meta), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    datasets_map: dict[str, list[str]] = raw_cfg.get("datasets", {})
    splits_cfg: dict[str, float] = raw_cfg.get("splits", {"train_frac": 0.80, "cal_frac": 0.15})

    results: dict[str, Any] = {}
    for task in args.tasks:
        if task not in datasets_map:
            raise KeyError(f"Task {task!r} not found in config datasets: {sorted(datasets_map)}")
        results[task] = run_task_validation(
            task=task,
            dataset_ids=datasets_map[task],
            cfg=cfg,
            splits_cfg=splits_cfg,
            thresholds=thresholds,
            output_dir=args.output_dir,
            probe_slices=args.probe_slices,
            eval_episodes=args.eval_episodes,
            ra_mppi_episodes=args.ra_mppi_episodes,
            max_eval_steps=args.max_eval_steps,
            max_episodes=args.max_episodes,
        )

    overall = "GO" if all(r["verdict"] == "GO" for r in results.values()) else "NO_GO"
    payload = {"overall_verdict": overall, "tasks": results}
    out_file = args.output_dir / "results.json"
    out_file.write_text(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"overall_verdict": overall, "output": str(out_file)}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
