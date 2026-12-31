"""Conformal shift detection, windowed TD residual checks, and Tier-2 UCB niche selection."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from calibqd._runtime import (
    _align_flat_tensor,
    _can_use_cuda_graph,
    _capture_cuda_graph,
    _get_wm_graph_cache,
    _module_graph_version,
    _world_model_device_dtype,
)
from calibqd.config import AgentConfig
from calibqd.conformal import MondrianEnsembleCalibrator
from calibqd.world_model import ValueEnsemble


def _table_dyn_median(table: Any, pred_return: float, stratum_dyn_errs: Any) -> float | None:
    fn = getattr(table, "dyn_median_for_pred", None)
    if fn is not None:
        return fn(pred_return)
    if stratum_dyn_errs is not None and stratum_dyn_errs.size > 0:
        return float(np.median(stratum_dyn_errs))
    return None


def _table_dyn_q80(table: Any, pred_return: float, stratum_dyn_errs: Any) -> float | None:
    fn = getattr(table, "dyn_q80_for_pred", None)
    if fn is not None:
        return fn(pred_return)
    if stratum_dyn_errs is not None and stratum_dyn_errs.size > 0:
        return float(np.quantile(stratum_dyn_errs, 0.80))
    return None


def _table_cal_dyn_median(table: Any) -> float:
    cached = getattr(table, "cal_dyn_median", None)
    if cached is not None:
        return float(cached)
    errs = getattr(table, "cal_dyn_errs", None)
    if errs is not None and errs.size > 0:
        return float(np.median(errs))
    return 0.0


@torch.no_grad()
def compute_window_pred_return(
    world_model: ValueEnsemble,
    window: Sequence[tuple[Tensor, Tensor, float]],
    descriptor: Tensor,
    config: AgentConfig,
) -> float | None:
    """Compute latent w-step predicted return for Mondrian bin lookup without spread/value-end overhead."""
    w = config.online_window
    if len(window) < w:
        return None
    wm_device, wm_dtype = _world_model_device_dtype(world_model)
    start_state = _align_flat_tensor(
        window[0][0], world_model.state_dim, "window[0][0]", wm_device, wm_dtype
    ).unsqueeze(0)
    actions = torch.stack(
        [
            _align_flat_tensor(entry[1], world_model.action_dim, "window_action", wm_device, wm_dtype)
            for entry in window
        ],
        dim=0,
    ).unsqueeze(0)
    desc = _align_flat_tensor(descriptor, world_model.desc_dim, "descriptor", wm_device, wm_dtype).reshape(1, -1)

    gamma_f = float(config.gamma)
    k = world_model.config.ensemble_size
    z_cur = world_model.encode_k(start_state)
    z_steps: list[Tensor] = [z_cur]
    for step in range(w):
        act_k = actions[:, step, :].unsqueeze(0).expand(k, -1, -1)
        z_cur = z_cur + world_model.dynamics_heads(torch.cat([z_cur, act_k], dim=-1))
        z_steps.append(z_cur)

    z_prev = torch.stack(z_steps[:-1], dim=2)
    act_all = actions.unsqueeze(0).expand(k, -1, -1, -1)
    rewards_all = world_model.predict_rewards_k(z_prev, act_all)
    discounts = world_model._get_discounts(w, gamma_f, wm_device, wm_dtype)
    returns = torch.sum(rewards_all * discounts.view(1, 1, w), dim=2)
    desc_k = desc.unsqueeze(0).expand(k, -1, -1)
    v_end = world_model.predict_values_k(z_steps[-1], desc_k)
    returns = returns + (gamma_f ** w) * v_end
    return float(returns.mean(dim=0).reshape(()).item())


def _compute_window_td_details(
    world_model: ValueEnsemble,
    calibrator: MondrianEnsembleCalibrator,
    window: Sequence[tuple[Tensor, Tensor, float]],
    descriptor: Tensor,
    current_state: Tensor,
    config: AgentConfig,
    uncertainty_source: str,
) -> tuple[float, float, float, float] | None:
    """Return (td_residual, threshold, pred_return, raw_spread) once online_window steps are buffered."""
    wm_device, wm_dtype = _world_model_device_dtype(world_model)
    cur_s = _align_flat_tensor(current_state, world_model.state_dim, "current_state", wm_device, wm_dtype)
    desc = _align_flat_tensor(descriptor, world_model.desc_dim, "descriptor", wm_device, wm_dtype).reshape(1, -1)

    w = config.online_window
    if len(window) < w:
        return None

    start_state = _align_flat_tensor(window[0][0], world_model.state_dim, "window[0][0]", wm_device, wm_dtype).unsqueeze(0)
    actions = torch.stack(
        [
            _align_flat_tensor(entry[1], world_model.action_dim, "window_action", wm_device, wm_dtype)
            for entry in window
        ],
        dim=0,
    ).unsqueeze(0)

    g_obs = 0.0
    discount = 1.0
    for _, _, reward in window:
        g_obs += discount * reward
        discount *= config.gamma

    gamma_f = float(config.gamma)
    has_anchor = world_model.state_delta_anchor is not None
    if _can_use_cuda_graph(wm_device, wm_dtype, world_model, world_model.state_delta_anchor):
        cache = _get_wm_graph_cache(world_model)
        key = ("td_nom", _module_graph_version(world_model), w, gamma_f, has_anchor, wm_device, wm_dtype)
        runner = cache.get(key)
        if runner is None:
            buf_start_s = torch.zeros((1, world_model.state_dim), device=wm_device, dtype=wm_dtype)
            buf_actions = torch.zeros((1, w, world_model.action_dim), device=wm_device, dtype=wm_dtype)
            buf_cur_s = torch.zeros((1, world_model.state_dim), device=wm_device, dtype=wm_dtype)
            buf_desc = torch.zeros((1, world_model.desc_dim), device=wm_device, dtype=wm_dtype)
            buf_out = torch.zeros((4,), device=wm_device, dtype=wm_dtype)

            def _body() -> None:
                stats_g = world_model.rollout_return_stats(buf_start_s, buf_actions, buf_desc, gamma=gamma_f)
                v_now_g = world_model.mean_value(buf_cur_s, buf_desc).reshape(())
                buf_out[0].copy_(v_now_g)
                buf_out[1].copy_(stats_g.mean_return.reshape(()))
                buf_out[2].copy_(stats_g.value_spread.reshape(()))
                if stats_g.state_delta_spread is not None:
                    buf_out[3].copy_(stats_g.state_delta_spread.reshape(()))

            graph = _capture_cuda_graph(wm_device, _body)
            runner = (graph, buf_start_s, buf_actions, buf_cur_s, buf_desc, buf_out)
            cache[key] = runner

        graph, buf_start_s, buf_actions, buf_cur_s, buf_desc, buf_out = runner
        buf_start_s.copy_(start_state)
        buf_actions.copy_(actions)
        buf_cur_s[0].copy_(cur_s)
        buf_desc.copy_(desc)
        graph.replay()
        v_now, pred_return, val_f, dyn_f = buf_out.cpu().tolist()
        td_residual = abs(pred_return - (g_obs + discount * v_now))
        val_np = np.array([val_f], dtype=np.float32)
        dyn_np = np.array([dyn_f], dtype=np.float32) if has_anchor else None
        raw_spread = calibrator.combine_spreads(w, val_np, dyn_np, uncertainty_source)
        threshold = float(calibrator.scale(w, np.array([pred_return]), raw_spread)[0])
        return td_residual, threshold, pred_return, float(raw_spread[0])

    stats = world_model.rollout_return_stats(start_state, actions, desc, gamma=gamma_f)
    v_now_t = world_model.mean_value(cur_s.unsqueeze(0), desc).reshape(())
    if stats.state_delta_spread is not None:
        packed = torch.stack(
            [v_now_t, stats.mean_return.reshape(()), stats.value_spread.reshape(()), stats.state_delta_spread.reshape(())]
        ).cpu().tolist()
        v_now, pred_return, val_f, dyn_f = packed
        val_np = np.array([val_f], dtype=np.float32)
        dyn_np = np.array([dyn_f], dtype=np.float32)
    else:
        packed = torch.stack([v_now_t, stats.mean_return.reshape(()), stats.value_spread.reshape(())]).cpu().tolist()
        v_now, pred_return, val_f = packed
        val_np = np.array([val_f], dtype=np.float32)
        dyn_np = None

    td_residual = abs(pred_return - (g_obs + discount * v_now))
    raw_spread = calibrator.combine_spreads(w, val_np, dyn_np, uncertainty_source)
    threshold = float(calibrator.scale(w, np.array([pred_return]), raw_spread)[0])
    return td_residual, threshold, pred_return, float(raw_spread[0])


@torch.no_grad()
def compute_window_td_residual(
    world_model: ValueEnsemble,
    calibrator: MondrianEnsembleCalibrator,
    window: Sequence[tuple[Tensor, Tensor, float]],
    descriptor: Tensor,
    current_state: Tensor,
    config: AgentConfig,
    uncertainty_source: str,
) -> tuple[float, float] | None:
    """Return (td_residual, calibrated_threshold) once online_window transitions are buffered."""
    details = _compute_window_td_details(
        world_model=world_model,
        calibrator=calibrator,
        window=window,
        descriptor=descriptor,
        current_state=current_state,
        config=config,
        uncertainty_source=uncertainty_source,
    )
    if details is None:
        return None
    td_residual, threshold, _, _ = details
    return td_residual, threshold


def _compute_ucb_scores_vector(
    q_arr: NDArray[np.float64],
    u_arr: NDArray[np.float64],
    discounted_counts: NDArray[np.float64],
    step: int,
    config: AgentConfig,
) -> NDArray[np.float64]:
    log_term = math.log(step + 2.0)
    penalty = np.where(np.isnan(u_arr), np.nan, 0.0) if config.ucb_beta_val == 0.0 else config.ucb_beta_val * u_arr
    ucb_scores = q_arr - penalty + config.ucb_kappa * np.sqrt(log_term / (discounted_counts + 1.0))
    return np.where(np.isnan(ucb_scores), -np.inf, ucb_scores)


def _select_ucb_index_with_scores(
    q_values: NDArray[np.floating],
    uncertainty: NDArray[np.floating],
    ucb_counts: NDArray[np.float64],
    step: int,
    config: AgentConfig,
    tau_oos: float | None = None,
    exclude_niche: int | None = None,
    *,
    update_counts: bool = True,
    feasible_mask: NDArray[np.bool_] | None = None,
) -> tuple[int, float, NDArray[np.float64]]:
    q_arr = np.asarray(q_values, dtype=np.float64)
    u_arr = np.asarray(uncertainty, dtype=np.float64)
    if exclude_niche is not None and not (0 <= exclude_niche < u_arr.size):
        raise ValueError(f"exclude_niche {exclude_niche} out of range [0, {u_arr.size}).")
    effective_counts = ucb_counts * config.ucb_discount
    raw_scores = _compute_ucb_scores_vector(q_arr, u_arr, effective_counts, step, config)
    valid_mask = np.ones(u_arr.size, dtype=bool)
    if feasible_mask is not None:
        f_mask = np.asarray(feasible_mask, dtype=bool).reshape(-1)
        if f_mask.size != u_arr.size:
            raise ValueError(f"feasible_mask size {f_mask.size} != num_niches {u_arr.size}.")
        valid_mask &= f_mask
    if exclude_niche is not None and int(np.sum(valid_mask)) > 1:
        valid_mask[exclude_niche] = False
    if not np.any(valid_mask):
        return 0, math.inf, np.full(u_arr.size, -np.inf, dtype=np.float64)
    safe_scores = np.where(valid_mask, raw_scores, -np.inf)

    if tau_oos is not None:
        in_support = np.flatnonzero(valid_mask & np.isfinite(u_arr) & (u_arr <= tau_oos))
        if in_support.size > 0:
            best_idx = int(in_support[int(np.argmax(safe_scores[in_support]))])
        else:
            valid_indices = np.flatnonzero(valid_mask)
            best_idx = int(valid_indices[int(np.argmax(safe_scores[valid_indices]))])
    else:
        valid_indices = np.flatnonzero(valid_mask)
        best_idx = int(valid_indices[int(np.argmax(safe_scores[valid_indices]))])
    if update_counts:
        ucb_counts *= config.ucb_discount
        ucb_counts[best_idx] += 1.0
    return best_idx, float(np.min(u_arr[valid_mask])), raw_scores


def select_ucb_index(
    q_values: NDArray[np.floating],
    uncertainty: NDArray[np.floating],
    ucb_counts: NDArray[np.float64],
    step: int,
    config: AgentConfig,
    tau_oos: float | None = None,
    exclude_niche: int | None = None,
) -> tuple[int, float]:
    """Select archive niche via discounted UCB, preferring in-support options when tau_oos is set."""
    best_idx, min_u, _ = _select_ucb_index_with_scores(
        q_values,
        uncertainty,
        ucb_counts,
        step,
        config,
        tau_oos=tau_oos,
        exclude_niche=exclude_niche,
    )
    return best_idx, min_u


class ShiftDetector:
    """Online conformal TD + betting CUSUM + dynamics-RMSE shift detector state."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.window: deque[tuple[Tensor, Tensor, float]] = deque(maxlen=config.online_window)
        self.dyn_rmse_window: deque[float] = deque(maxlen=config.online_window)
        self.steps_since_check: int = 0
        self.violation_streak: int = 0
        self.in_alert: bool = False
        self.post_switch_clean_windows: int = 0
        self.adapted_clean_windows: int = 0
        self.cusum_score: float = 0.0
        self.fast_surprise_streak: int = 0
        self.tier3_stabilize_used: bool = False
        self.tier3_steps_remaining: int = 0
        self.tier2_reject_cooldown: int = 0

    def reset(self) -> None:
        self.window.clear()
        self.dyn_rmse_window.clear()
        self.steps_since_check = 0
        self.violation_streak = 0
        self.in_alert = False
        self.post_switch_clean_windows = 0
        self.adapted_clean_windows = 0
        self.cusum_score = 0.0
        self.fast_surprise_streak = 0
        self.tier3_stabilize_used = False
        self.tier3_steps_remaining = 0
        self.tier2_reject_cooldown = 0

    def clear_on_switch(self) -> None:
        """Reset transient monitoring buffers after an accepted Tier-2 switch or rollback."""
        self.reset()

    def record_step(self, s: Tensor, a: Tensor, reward: float) -> None:
        self.window.append((s, a, reward))
        self.steps_since_check += 1

    def record_step_rmse(self, step_rmse: float, step_thr: float | None) -> None:
        self.dyn_rmse_window.append(step_rmse)
        if step_thr is not None and step_rmse > step_thr:
            self.fast_surprise_streak += 1
        else:
            self.fast_surprise_streak = 0

    def is_fast_surprise(self, step: int, on_nominal: bool) -> bool:
        if self.config.detector_mode == "conformal_only":
            return False
        return (
            self.fast_surprise_streak >= 2
            and step >= self.config.residual_min_steps
            and not self.in_alert
            and on_nominal
        )

    def update_cusum(self, p_val: float | None) -> None:
        if self.config.detector_mode == "rmse_only":
            return
        if p_val is not None and math.isfinite(p_val):
            kappa = self.config.conformal_cusum_kappa
            drift = self.config.conformal_cusum_drift
            log_e = math.log(kappa * (max(float(p_val), 0.005) ** (kappa - 1.0)))
            self.cusum_score = float(
                min(max(self.cusum_score + log_e - drift, 0.0), self.config.conformal_cusum_max)
            )

    def evaluate_window_alarm(
        self,
        *,
        on_nominal: bool,
        td_res: float,
        thresh: float,
        mean_dyn_rmse: float | None,
        stratum_dyn_thr: float | None,
        stratum_dyn_q50: float | None,
        stratum_dyn_q80: float | None,
        step_dyn_thr: float | None,
        fast_surprise: bool,
    ) -> tuple[bool, bool, bool, bool]:
        """Return (confirmed_violation, single_violation, cusum_alert, severe_dyn_violation)."""
        mode = self.config.detector_mode
        window_max_dyn = max(self.dyn_rmse_window) if self.dyn_rmse_window else None
        severe_dyn_violation = bool(
            mode != "conformal_only"
            and on_nominal
            and (
                (stratum_dyn_thr is not None and mean_dyn_rmse is not None and mean_dyn_rmse > stratum_dyn_thr)
                or (step_dyn_thr is not None and window_max_dyn is not None and window_max_dyn > step_dyn_thr)
            )
        )
        if mode == "rmse_only":
            single_violation = severe_dyn_violation
            cusum_alert = False
        elif mode == "conformal_dyn":
            # Policy-invariant conformalized dynamics RMSE + split-conformal p_dyn CUSUM.
            single_violation = severe_dyn_violation
            cusum_alert = (self.cusum_score >= self.config.conformal_cusum_threshold) and (
                stratum_dyn_q80 is None or mean_dyn_rmse is None or mean_dyn_rmse > stratum_dyn_q80
            )
        elif mode == "conformal_only":
            single_violation = td_res > thresh
            cusum_alert = self.cusum_score >= self.config.conformal_cusum_threshold
        elif on_nominal and stratum_dyn_q50 is not None and mean_dyn_rmse is not None:
            assert stratum_dyn_q80 is not None
            extreme_td_violation = (not self.config.disable_extreme_td_bypass) and (td_res > 2.5 * thresh)
            single_violation = (
                ((td_res > thresh) and (mean_dyn_rmse > stratum_dyn_q50))
                or extreme_td_violation
                or severe_dyn_violation
            )
            cusum_alert = (self.cusum_score >= self.config.conformal_cusum_threshold) and (
                mean_dyn_rmse > stratum_dyn_q80 or extreme_td_violation
            )
        else:
            single_violation = td_res > thresh
            cusum_alert = self.cusum_score >= self.config.conformal_cusum_threshold

        if self.in_alert:
            exit_ok = (
                (not single_violation) and (not cusum_alert)
                if self.config.symmetric_alert_exit
                else (not single_violation) and (self.cusum_score < self.config.conformal_cusum_threshold)
            )
            if exit_ok:
                self.in_alert = False
                self.violation_streak = 0
                self.cusum_score = 0.0
                confirmed_violation = False
            else:
                confirmed_violation = True
        else:
            if single_violation:
                self.violation_streak += 1
                self.post_switch_clean_windows = 0
                self.adapted_clean_windows = 0
            else:
                self.violation_streak = 0
            if cusum_alert or fast_surprise or severe_dyn_violation:
                self.post_switch_clean_windows = 0
                self.adapted_clean_windows = 0
            confirmed_violation = (
                fast_surprise
                or severe_dyn_violation
                or cusum_alert
                or (self.violation_streak >= self.config.confirm_windows)
            )
        return confirmed_violation, single_violation, cusum_alert, severe_dyn_violation


class Tier2Selector:
    """Discounted-UCB backup selector, dominance margin check, and nominal rollback/probing."""

    def __init__(self, num_niches: int, config: AgentConfig) -> None:
        self.config = config
        self.ucb_counts = np.zeros(num_niches, dtype=np.float64)

    def reset(self) -> None:
        self.ucb_counts.fill(0.0)

    def commit_switch(self, niche_idx: int) -> None:
        self.ucb_counts *= self.config.ucb_discount
        self.ucb_counts[niche_idx] += 1.0

    def score_all(
        self, q_np: NDArray[np.floating], u_cal: NDArray[np.floating], step: int
    ) -> NDArray[np.float64]:
        disc_counts = self.ucb_counts * self.config.ucb_discount
        return _compute_ucb_scores_vector(q_np, u_cal, disc_counts, step, self.config)

    def select_backup(
        self,
        q_np: NDArray[np.floating],
        u_cal: NDArray[np.floating],
        *,
        step: int,
        active_niche: int,
        tau_oos: float | None = None,
        exclude_niche: int | None = None,
        update_counts: bool = False,
        feasible_mask: NDArray[np.bool_] | None = None,
    ) -> tuple[int, float, float, float, float]:
        """Return (best_idx, min_u_cal, best_ucb, current_ucb, best_u_cal)."""
        best_idx, min_u_cal, safe_scores = _select_ucb_index_with_scores(
            q_np,
            u_cal,
            self.ucb_counts,
            step,
            self.config,
            tau_oos=tau_oos,
            exclude_niche=exclude_niche,
            update_counts=update_counts,
            feasible_mask=feasible_mask,
        )
        return (
            best_idx,
            min_u_cal,
            float(safe_scores[best_idx]),
            float(safe_scores[active_niche]),
            float(u_cal[best_idx]),
        )

    def should_switch(
        self,
        *,
        best_alt_idx: int,
        active_niche: int,
        nominal_niche: int,
        min_u_cal: float,
        best_u_cal: float,
        tau_oos: float,
        best_alt_ucb: float,
        current_ucb: float,
        current_u_cal: float | None = None,
    ) -> bool:
        """Enforce support bound and optional uncertainty-scaled dominance margin before switching."""
        if best_alt_idx == active_niche or min_u_cal > tau_oos:
            return False
        if self.config.switch_margin is None:
            return True
        margin = float(self.config.switch_margin)
        if active_niche == nominal_niche and self.config.switch_margin_uncertainty_scale > 0.0:
            if self.config.tier2_differential_margin and current_u_cal is not None:
                u_term = max(float(best_u_cal) - float(current_u_cal), 0.0)
            else:
                u_term = max(float(best_u_cal), 0.0)
            margin += self.config.switch_margin_uncertainty_scale * u_term
        return best_alt_ucb >= current_ucb + margin

    def score_pair(
        self,
        q_nom: float,
        q_act: float,
        u_nom: float,
        u_act: float,
        *,
        step: int,
        nominal_niche: int,
        active_niche: int,
    ) -> tuple[float, float]:
        q_pair = np.array([q_nom, q_act], dtype=np.float64)
        u_pair = np.array([u_nom, u_act], dtype=np.float64)
        cnt_pair = np.array(
            [self.ucb_counts[nominal_niche], self.ucb_counts[active_niche]], dtype=np.float64
        ) * self.config.ucb_discount
        scores = _compute_ucb_scores_vector(q_pair, u_pair, cnt_pair, step, self.config)
        return float(scores[0]), float(scores[1])

    def nominal_beats_active_pair(
        self,
        q_nom: float,
        q_act: float,
        u_nom: float,
        u_act: float,
        *,
        step: int,
        nominal_niche: int,
        active_niche: int,
        tau_oos: float,
        margin: float | None = None,
    ) -> bool:
        """Check whether nominal_niche is in support and beats active_niche using 2-niche scores."""
        if not (math.isfinite(u_nom) and u_nom <= tau_oos):
            return False
        nom_score, cur_score = self.score_pair(
            q_nom, q_act, u_nom, u_act, step=step, nominal_niche=nominal_niche, active_niche=active_niche
        )
        if margin is not None:
            return nom_score >= cur_score + margin if margin > 0.0 else nom_score > cur_score
        if self.config.switch_margin is not None and self.config.switch_margin > 0.0:
            return nom_score >= cur_score + self.config.switch_margin
        return nom_score > cur_score
