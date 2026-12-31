"""Pure NumPy/PyTorch statistical verification and uncertainty diagnostics."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import Tensor

from calibqd.config import CalibQDConfig
from calibqd.conformal import MondrianEnsembleCalibrator
from calibqd.datasets import DescriptorFn, Episode, sample_calibration_slices
from calibqd.world_model import ValueEnsemble

FloatArray = NDArray[np.float64]


def _as_finite_1d(values: ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a non-empty finite 1D array.")
    return arr


def _average_ranks(values: FloatArray) -> FloatArray:
    """Compute 1-based average ranks handling ties identically to scipy.stats.rankdata."""
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    n = values.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rho(x: ArrayLike, y: ArrayLike) -> float:
    """Compute tie-aware Spearman rank correlation, returning 0.0 for constant inputs."""
    arr_x = _as_finite_1d(x, "x")
    arr_y = _as_finite_1d(y, "y")
    if arr_x.size != arr_y.size:
        raise ValueError(f"Mismatched lengths for spearman_rho: {arr_x.size} vs {arr_y.size}.")
    if arr_x.size < 2:
        return 0.0

    rx = _average_ranks(arr_x)
    ry = _average_ranks(arr_y)
    dx = rx - float(np.mean(rx))
    dy = ry - float(np.mean(ry))
    denom = math.sqrt(float(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom <= 0.0:
        return 0.0
    return float(np.clip(float(np.dot(dx, dy)) / denom, -1.0, 1.0))


def bootstrap_ci(
    values: ArrayLike,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute percentile bootstrap confidence interval returning (mean, lo, hi)."""
    arr = _as_finite_1d(values, "values")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1; got {n_resamples}.")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1); got {alpha}.")

    mean = float(np.mean(arr))
    if arr.size == 1:
        return mean, mean, mean

    rng = np.random.default_rng(seed)
    chunk_size = max(1, min(n_resamples, 5_000_000 // arr.size))
    boot_means = np.empty(n_resamples, dtype=np.float64)
    offset = 0
    while offset < n_resamples:
        take = min(chunk_size, n_resamples - offset)
        indices = rng.integers(0, arr.size, size=(take, arr.size))
        boot_means[offset : offset + take] = arr[indices].mean(axis=1)
        offset += take

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean, lo, hi


def paired_permutation_pvalue(
    a: ArrayLike,
    b: ArrayLike,
    n_resamples: int = 5000,
    seed: int = 42,
) -> float:
    """Two-sided paired sign-flip permutation p-value for H0: mean(a - b) == 0."""
    arr_a = _as_finite_1d(a, "a")
    arr_b = _as_finite_1d(b, "b")
    if arr_a.size != arr_b.size:
        raise ValueError(f"Mismatched lengths for paired permutation test: {arr_a.size} vs {arr_b.size}.")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1; got {n_resamples}.")

    diffs = arr_a - arr_b
    obs_stat = abs(float(np.mean(diffs)))
    if np.all(diffs == 0.0):
        return 1.0

    threshold = obs_stat * (1.0 - 1e-12)
    # Exact 2^n sign-flip enumeration for small seed counts (n <= 12) removes Monte Carlo jitter.
    if diffs.size <= 12:
        n_bits = diffs.size
        n_total = 1 << n_bits
        ints = np.arange(n_total, dtype=np.uint32)[:, None]
        bits = (ints >> np.arange(n_bits, dtype=np.uint32)[None, :]) & 1
        signs = bits.astype(np.int8) * 2 - 1
        perm_stats = np.abs((signs * diffs[None, :]).mean(axis=1))
        hits = int(np.sum(perm_stats >= threshold))
        return float(hits / n_total)

    rng = np.random.default_rng(seed)
    chunk_size = max(1, min(n_resamples, 5_000_000 // diffs.size))
    hits = 0
    done = 0
    while done < n_resamples:
        take = min(chunk_size, n_resamples - done)
        signs = rng.integers(0, 2, size=(take, diffs.size), dtype=np.int8) * 2 - 1
        perm_stats = np.abs((signs * diffs[None, :]).mean(axis=1))
        hits += int(np.sum(perm_stats >= threshold))
        done += take

    # Phipson-Smyth (1 + hits) / (n_resamples + 1) yields exact valid Monte Carlo p-values.
    return float((1 + hits) / (n_resamples + 1))


def compute_bootstrapped_td_targets(
    world_model: ValueEnsemble,
    slices: Mapping[str, Tensor],
    gamma: float,
    *,
    use_mc_targets: bool = False,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray | None]:
    """Evaluate L-step rollouts and compute bootstrapped TD targets (or exact offline MC returns)."""
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must lie in (0, 1]; got {gamma}.")

    param = next(world_model.parameters())
    device, dtype = param.device, param.dtype

    states = slices["states"].to(device=device, dtype=dtype)
    actions = slices["actions"].to(device=device, dtype=dtype)
    rewards = slices["rewards"].to(device=device, dtype=dtype)
    descriptors = slices["descriptors"].to(device=device, dtype=dtype)

    if states.ndim != 3 or actions.ndim != 3 or rewards.ndim != 2 or descriptors.ndim != 2:
        raise ValueError("Invalid slice tensor ranks in slices dict.")
    batch_size, horizon, _ = actions.shape
    if states.shape[0] != batch_size or states.shape[1] != horizon + 1:
        raise ValueError(
            f"states must have shape [{batch_size}, {horizon + 1}, Ds]; got {tuple(states.shape)}."
        )
    if rewards.shape != (batch_size, horizon):
        raise ValueError(f"rewards must have shape [{batch_size}, {horizon}]; got {tuple(rewards.shape)}.")
    if descriptors.shape[0] != batch_size:
        raise ValueError(f"descriptors batch size {descriptors.shape[0]} != {batch_size}.")

    was_training = world_model.training
    world_model.eval()
    try:
        with torch.no_grad():
            stats = world_model.rollout_return_stats(
                states[:, 0, :], actions, descriptors, gamma=gamma
            )
            if use_mc_targets and "mc_returns_start" in slices:
                td_targets = slices["mc_returns_start"].to(device=device, dtype=dtype).reshape(batch_size)
            else:
                discounts = (
                    world_model._get_discounts(horizon, float(gamma), device, dtype)
                    if hasattr(world_model, "_get_discounts")
                    else torch.pow(
                        torch.full((horizon,), float(gamma), device=device, dtype=dtype),
                        torch.arange(horizon, device=device, dtype=dtype),
                    )
                )
                g_obs = torch.sum(rewards * discounts.unsqueeze(0), dim=1)
                v_end = world_model.mean_value(states[:, -1, :], descriptors)
                td_targets = g_obs + (float(gamma) ** horizon) * v_end
    finally:
        world_model.train(was_training)

    pred_returns = stats.mean_return.detach().cpu().numpy().astype(np.float64)
    targets_np = td_targets.detach().cpu().numpy().astype(np.float64)
    value_spreads = stats.value_spread.detach().cpu().numpy().astype(np.float64)
    state_delta_spreads = (
        stats.state_delta_spread.detach().cpu().numpy().astype(np.float64)
        if stats.state_delta_spread is not None
        else None
    )
    return pred_returns, targets_np, value_spreads, state_delta_spreads


def positive_median(values: ArrayLike) -> float:
    """Return positive median (falling back to positive mean or 1.0) for spread normalization."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    med = float(np.median(arr))
    if med > 1e-8:
        return med
    mean = float(np.mean(arr))
    return mean if mean > 1e-8 else 1.0


@torch.no_grad()
def _compute_open_loop_descriptor_stats(
    world_model: ValueEnsemble,
    slices: Mapping[str, Tensor],
    tensor_descriptor_fn: Callable[[Tensor, Tensor], Tensor],
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Roll out K state-delta heads open-loop to get (pred_desc, sigma_desc, true_desc)."""
    anchor = world_model.state_delta_anchor
    assert anchor is not None
    was_training = anchor.training
    anchor.eval()
    try:
        a_param = next(anchor.parameters())
        s_seq = slices["states"].to(device=a_param.device, dtype=a_param.dtype)
        a_seq = slices["actions"].to(device=a_param.device, dtype=a_param.dtype)
        k = world_model.config.ensemble_size
        horizon = int(a_seq.shape[1])
        cur_k = s_seq[:, 0, :].unsqueeze(0).expand(k, -1, -1)
        s_steps = [cur_k]
        for step in range(horizon):
            act_k = a_seq[:, step, :].unsqueeze(0).expand(k, -1, -1)
            cur_k = cur_k + anchor.predict_deltas_per_head(cur_k, act_k)
            s_steps.append(cur_k)
        s_roll = torch.stack(s_steps, dim=2)  # [K, B, H+1, Ds]
        a_roll = a_seq.unsqueeze(0).expand(k, -1, -1, -1)  # [K, B, H, Da]
        d_k = tensor_descriptor_fn(s_roll, a_roll)  # [K, B, Dc]
        pred_desc = d_k.mean(dim=0).detach().cpu().numpy().astype(np.float64)
        sigma_desc = d_k.std(dim=0, unbiased=False).detach().cpu().numpy().astype(np.float64)
        true_desc = tensor_descriptor_fn(s_seq, a_seq).detach().cpu().numpy().astype(np.float64)
        return pred_desc, sigma_desc, true_desc
    finally:
        anchor.train(was_training)


def fit_calibrators(
    world_model: ValueEnsemble,
    cal_episodes: Sequence[Episode],
    cfg: CalibQDConfig,
    rng: np.random.Generator,
    device: torch.device,
    descriptor_fn: DescriptorFn | None = None,
    sources: Sequence[str] = ("value", "state_delta", "max", "rms"),
    *,
    val_episodes: Sequence[Episode] | None = None,
    use_mc_targets_for_horizon: bool = False,
    use_pac_horizons: tuple[int, ...] | None = None,
    tensor_descriptor_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
) -> dict[str, MondrianEnsembleCalibrator]:
    """Fit paired offline Mondrian calibrators across (online_window, horizon) on cal_episodes.

    When ``val_episodes`` is provided, quadrature medians (val_ref, dyn_ref), spread floors,
    and Mondrian stratum bin edges are fitted strictly on ``val_episodes`` so Proposition 1's
    calibration-independence condition holds literally on ``cal_episodes``.
    """
    valid_sources = {"value", "state_delta", "max", "rms"}
    invalid = [src for src in sources if src not in valid_sources]
    if invalid:
        raise ValueError(f"Unsupported uncertainty sources {invalid}; expected subset of {sorted(valid_sources)}.")

    w = cfg.world_model.online_window
    h = cfg.world_model.horizon
    slices_by_h = {
        horizon: sample_calibration_slices(
            cal_episodes,
            horizon=horizon,
            rng=rng,
            device=device,
            descriptor_fn=descriptor_fn,
            # Match offline H-step archive calibration to t=0 launch states while keeping w-step online checks across all timesteps.
            start_at_zero=(horizon == h),
            gamma=cfg.world_model.gamma,
        )
        for horizon in (w, h)
    }
    val_slices_by_h: dict[int, dict[str, Tensor]] | None = None
    if val_episodes is not None:
        val_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        val_slices_by_h = {
            horizon: sample_calibration_slices(
                val_episodes,
                horizon=horizon,
                rng=val_rng,
                device=device,
                descriptor_fn=descriptor_fn,
                start_at_zero=(horizon == h),
                gamma=cfg.world_model.gamma,
            )
            for horizon in (w, h)
        }

    calibrators = {src: MondrianEnsembleCalibrator(cfg.conformal) for src in sources}
    if use_pac_horizons is not None:
        pac_horizons = tuple(use_pac_horizons)
    elif cfg.conformal.pac_on_horizon:
        pac_horizons = (w, h)
    else:
        pac_horizons = (w,)
    for horizon, slices in slices_by_h.items():
        use_pac = horizon in pac_horizons
        use_mc = bool(use_mc_targets_for_horizon and horizon == h)
        dyn_rmse_threshold: float | None = None
        step_dyn_rmse_threshold: float | None = None
        cal_dyn_errs: FloatArray | None = None
        if horizon == w and world_model.state_delta_anchor is not None:
            anchor = world_model.state_delta_anchor
            was_anchor_training = anchor.training
            anchor.eval()
            try:
                with torch.no_grad():
                    a_param = next(anchor.parameters())
                    s_seq = slices["states"].to(device=a_param.device, dtype=a_param.dtype)
                    a_seq = slices["actions"].to(device=a_param.device, dtype=a_param.dtype)
                    s_in = s_seq[:, :-1, :]
                    ns_in = s_seq[:, 1:, :]
                    nom_delta, _ = anchor.predict_stats(s_in, a_seq)
                    norm_err = (ns_in - s_in - nom_delta) / anchor.delta_std
                    errs = norm_err.pow(2).mean(dim=(1, 2)).sqrt().detach().cpu().numpy()
                    ep_max_step = norm_err.pow(2).mean(dim=2).sqrt().amax(dim=1).detach().cpu().numpy()
                cal_dyn_errs = errs
                dyn_rmse_threshold = max(float(np.quantile(errs, 0.95)) * 1.75, 1e-6)
                step_dyn_rmse_threshold = max(float(np.quantile(ep_max_step, 0.99)) * 1.35, 1e-6)
            finally:
                anchor.train(was_anchor_training)

        preds, targets, val_spread, dyn_spread = compute_bootstrapped_td_targets(
            world_model, slices, gamma=cfg.world_model.gamma, use_mc_targets=use_mc
        )

        pred_descs: FloatArray | None = None
        target_descs: FloatArray | None = None
        raw_desc_spreads: FloatArray | None = None
        pre_desc_floors: FloatArray | None = None
        if horizon == h and tensor_descriptor_fn is not None and world_model.state_delta_anchor is not None:
            # Sample one independent mid-episode H-step slice per calibration episode so steady-state
            # descriptors (e.g. locomotion velocity) match operational Suite-A rollouts without t=0 bias.
            desc_cal_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
            desc_cal_slices = sample_calibration_slices(
                cal_episodes,
                horizon=horizon,
                rng=desc_cal_rng,
                device=device,
                descriptor_fn=descriptor_fn,
                start_at_zero=False,
                gamma=cfg.world_model.gamma,
            )
            pred_descs, raw_desc_spreads, target_descs = _compute_open_loop_descriptor_stats(
                world_model, desc_cal_slices, tensor_descriptor_fn
            )
            if val_episodes is not None:
                desc_val_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
                desc_val_slices = sample_calibration_slices(
                    val_episodes,
                    horizon=horizon,
                    rng=desc_val_rng,
                    device=device,
                    descriptor_fn=descriptor_fn,
                    start_at_zero=False,
                    gamma=cfg.world_model.gamma,
                )
                _, v_desc_sp, _ = _compute_open_loop_descriptor_stats(
                    world_model, desc_val_slices, tensor_descriptor_fn
                )
                pre_desc_floors = np.maximum(
                    np.quantile(v_desc_sp, cfg.conformal.floor_quantile, axis=0).astype(np.float64),
                    1e-4,
                )

        # Fit preprocessing scales, spread floors, and stratum bin edges on D_val when supplied.
        pre_bin_edges: FloatArray | None = None
        pre_floors: dict[str, float] | None = None
        if val_slices_by_h is not None:
            v_preds, _, v_val_sp, v_dyn_sp = compute_bootstrapped_td_targets(
                world_model, val_slices_by_h[horizon], gamma=cfg.world_model.gamma, use_mc_targets=use_mc
            )
            val_ref = positive_median(v_val_sp)
            dyn_ref_val = positive_median(v_dyn_sp) if v_dyn_sp is not None else 1.0
            n_strata = (
                cfg.conformal.num_strata
                if preds.size >= cfg.conformal.num_strata * cfg.conformal.min_stratum_episodes
                else (
                    cfg.conformal.fallback_strata
                    if preds.size >= cfg.conformal.fallback_strata * cfg.conformal.min_stratum_episodes
                    else 1
                )
            )
            if n_strata > 1:
                q_grid = np.linspace(0.0, 1.0, n_strata + 1)[1:-1]
                pre_bin_edges = np.quantile(v_preds, q_grid).astype(np.float64)
            else:
                pre_bin_edges = np.empty((0,), dtype=np.float64)
            if v_dyn_sp is not None:
                v_raw_by_src = {
                    "value": v_val_sp,
                    "state_delta": v_dyn_sp,
                    "max": np.maximum(v_val_sp / val_ref, v_dyn_sp / dyn_ref_val),
                    "rms": np.hypot(v_val_sp / val_ref, v_dyn_sp / dyn_ref_val),
                }
            else:
                v_raw_by_src = {"value": v_val_sp}
            pre_floors = {
                src: max(float(np.quantile(arr, cfg.conformal.floor_quantile)), 1e-6)
                for src, arr in v_raw_by_src.items()
            }
        else:
            val_ref = positive_median(val_spread)
            dyn_ref_val = positive_median(dyn_spread) if dyn_spread is not None else 1.0

        if dyn_spread is not None:
            dyn_ref = dyn_ref_val
            raw_by_source = {
                "value": val_spread,
                "state_delta": dyn_spread,
                "max": np.maximum(val_spread / val_ref, dyn_spread / dyn_ref),
                "rms": np.hypot(val_spread / val_ref, dyn_spread / dyn_ref),
            }
            for src, cal in calibrators.items():
                cal.fit_horizon(
                    horizon,
                    preds,
                    targets,
                    raw_by_source[src],
                    value_ref_scale=val_ref,
                    state_delta_ref_scale=dyn_ref,
                    use_pac=use_pac,
                    dyn_rmse_threshold=dyn_rmse_threshold,
                    cal_dyn_errs=cal_dyn_errs,
                    step_dyn_rmse_threshold=step_dyn_rmse_threshold,
                    spread_floor=None if pre_floors is None else pre_floors[src],
                    bin_edges=pre_bin_edges,
                    pred_descriptors=pred_descs,
                    target_descriptors=target_descs,
                    raw_desc_spreads=raw_desc_spreads,
                    desc_spread_floors=pre_desc_floors,
                )
        else:
            if "value" in calibrators:
                calibrators["value"].fit_horizon(
                    horizon,
                    preds,
                    targets,
                    val_spread,
                    use_pac=use_pac,
                    dyn_rmse_threshold=dyn_rmse_threshold,
                    cal_dyn_errs=cal_dyn_errs,
                    step_dyn_rmse_threshold=step_dyn_rmse_threshold,
                    spread_floor=None if pre_floors is None else pre_floors["value"],
                    bin_edges=pre_bin_edges,
                    pred_descriptors=pred_descs,
                    target_descriptors=target_descs,
                    raw_desc_spreads=raw_desc_spreads,
                    desc_spread_floors=pre_desc_floors,
                )
            calibrators.pop("state_delta", None)
            calibrators.pop("max", None)
            calibrators.pop("rms", None)
    return calibrators


def evaluate_uncertainty_ranking(
    world_model: ValueEnsemble,
    calibrator: MondrianEnsembleCalibrator,
    horizon: int,
    slices: Mapping[str, Tensor],
    gamma: float,
    uncertainty_source: str = "value",
    precomputed_td: tuple[FloatArray, FloatArray, FloatArray, FloatArray | None] | None = None,
) -> dict[str, Any]:
    """Compare Spearman error ranking across uncertainty signals plus raw vs Mondrian coverage."""
    if uncertainty_source not in {"value", "state_delta", "max", "rms"}:
        raise ValueError("uncertainty_source must be 'value', 'state_delta', 'max', or 'rms'.")
    slice_horizon = int(slices["actions"].shape[1])
    if slice_horizon != horizon:
        raise ValueError(f"Slice action horizon ({slice_horizon}) != requested horizon ({horizon}).")

    if precomputed_td is not None:
        pred_returns, td_targets, value_spreads, state_delta_spreads = precomputed_td
        expected_n = int(slices["actions"].shape[0])
        if (
            pred_returns.shape[0] != expected_n
            or td_targets.shape[0] != expected_n
            or value_spreads.shape[0] != expected_n
            or (state_delta_spreads is not None and state_delta_spreads.shape[0] != expected_n)
        ):
            raise ValueError(f"precomputed_td batch size does not match slices batch size ({expected_n}).")
    else:
        pred_returns, td_targets, value_spreads, state_delta_spreads = compute_bootstrapped_td_targets(
            world_model, slices, gamma
        )
    abs_errors = np.abs(pred_returns - td_targets)

    rho_value = spearman_rho(value_spreads, abs_errors)
    if state_delta_spreads is not None:
        rho_state_delta: float | None = spearman_rho(state_delta_spreads, abs_errors)
        norm_max = calibrator.combine_spreads(horizon, value_spreads, state_delta_spreads, "max")
        rho_max = spearman_rho(norm_max, abs_errors)
        norm_rms = calibrator.combine_spreads(horizon, value_spreads, state_delta_spreads, "rms")
        rho_rms: float | None = spearman_rho(norm_rms, abs_errors)
    else:
        rho_state_delta = None
        rho_max = rho_value
        rho_rms = rho_value

    if uncertainty_source in {"state_delta", "max", "rms"} and state_delta_spreads is None:
        raise ValueError(
            f"uncertainty_source={uncertainty_source!r} requested, but world_model has no anchor."
        )
    active_spreads = calibrator.combine_spreads(
        horizon, value_spreads, state_delta_spreads, uncertainty_source
    )

    raw_1sigma_coverage = float(np.mean(abs_errors <= value_spreads))
    cal_bounds = calibrator.scale(horizon, pred_returns, active_spreads)
    mondrian_overall_coverage = float(np.mean(abs_errors <= cal_bounds))
    mondrian_stratum_coverage = calibrator.stratum_coverage(
        horizon, pred_returns, td_targets, active_spreads
    )
    mondrian_min_stratum_coverage = (
        float(min(mondrian_stratum_coverage.values())) if mondrian_stratum_coverage else 0.0
    )

    return {
        "horizon": int(horizon),
        "num_samples": int(abs_errors.size),
        "uncertainty_source": uncertainty_source,
        "spearman_rho": {
            "value": float(rho_value),
            "state_delta": float(rho_state_delta) if rho_state_delta is not None else None,
            "max": float(rho_max),
            "rms": float(rho_rms) if rho_rms is not None else None,
        },
        "raw_1sigma_coverage": raw_1sigma_coverage,
        "mondrian_overall_coverage": mondrian_overall_coverage,
        "mondrian_stratum_coverage": mondrian_stratum_coverage,
        "mondrian_min_stratum_coverage": mondrian_min_stratum_coverage,
        "mean_abs_error": float(np.mean(abs_errors)),
        "mean_value_spread": float(np.mean(value_spreads)),
        "mean_calibrated_bound": float(np.mean(cal_bounds)),
    }
