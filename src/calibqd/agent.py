"""Three-tier online dual-process controller with rolling residual-adapted RA-MPPI."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import ArrayLike, NDArray
from torch import Tensor

from calibqd._runtime import (
    _align_flat_tensor,
    _can_use_cuda_graph,
    _capture_cuda_graph,
    _get_wm_graph_cache,
    _module_device_dtype,
    _module_graph_version,
    _world_model_device_dtype,
)
from calibqd.adapters import (
    CoupledFeatureRidgeAdapter,
    OnlineSGDDynamicsAdapter,
    ResidualDynamicsAdapter,
    _observe_dyn_step_fast,
    compute_state_delta_residual,
    compute_state_delta_residual_and_nominal,
)
from calibqd.config import AgentConfig
from calibqd.conformal import MondrianEnsembleCalibrator
from calibqd.detector import (
    ShiftDetector,
    Tier2Selector,
    _compute_window_td_details,
    _table_cal_dyn_median,
    _table_dyn_median,
    _table_dyn_q80,
    compute_window_pred_return,
    compute_window_td_residual,
    select_ucb_index,
)
from calibqd.mppi import (
    _rollout_warmstart_policy_fast,
    run_mppi_plan,
    run_mppi_plan_with_mean,
    score_mppi_batch,
)
from calibqd.policy import LatentActor
from calibqd.world_model import ValueEnsemble

__all__ = [
    "CoupledFeatureRidgeAdapter",
    "DualProcessAgent",
    "OnlineSGDDynamicsAdapter",
    "ResidualDynamicsAdapter",
    "ShiftDetector",
    "StepInfo",
    "Tier2Selector",
    "compute_state_delta_residual",
    "compute_state_delta_residual_and_nominal",
    "compute_window_td_residual",
    "run_mppi_plan",
    "run_mppi_plan_with_mean",
    "score_mppi_batch",
    "select_ucb_index",
]


@dataclass(frozen=True)
class StepInfo:
    mode: str
    active_niche: int
    td_residual: float | None
    threshold: float | None
    min_archive_uncertainty: float | None
    residual_adapted: bool
    step_ms: float = 0.0


class DualProcessAgent:
    """Three-speed controller: System 1 -> discounted-UCB niche switch -> RA-MPPI."""

    def __init__(
        self,
        actor: LatentActor,
        world_model: ValueEnsemble,
        calibrator: MondrianEnsembleCalibrator,
        archive_descriptors: Tensor,
        config: AgentConfig | None = None,
        uncertainty_source: str = "value",
        nominal_niche: int = 0,
        use_base_on_nominal: bool = True,
        nominal_policy: nn.Module | None = None,
        adapted_niche_value_weight: float = 0.0,
        residual_adapter: ResidualDynamicsAdapter | None = None,
        archive_desc_uncertainty: Tensor | None = None,
        tensor_descriptor_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    ) -> None:
        if archive_descriptors.ndim != 2 or archive_descriptors.shape[0] == 0:
            raise ValueError("archive_descriptors must have shape [num_niches, desc_dim].")
        if not 0 <= nominal_niche < archive_descriptors.shape[0]:
            raise ValueError(
                f"nominal_niche {nominal_niche} out of range [0, {archive_descriptors.shape[0]})."
            )
        if archive_descriptors.shape[1] != world_model.desc_dim:
            raise ValueError(
                f"archive_descriptors width {archive_descriptors.shape[1]} != world_model.desc_dim={world_model.desc_dim}."
            )
        if not torch.all(torch.isfinite(archive_descriptors)):
            raise ValueError("archive_descriptors must contain only finite values.")
        if actor.latent_dim != world_model.config.latent_dim:
            raise ValueError(
                f"actor.latent_dim ({actor.latent_dim}) != world_model.config.latent_dim ({world_model.config.latent_dim})."
            )
        if actor.action_dim != world_model.action_dim:
            raise ValueError(
                f"actor.action_dim ({actor.action_dim}) != world_model.action_dim ({world_model.action_dim})."
            )
        if actor.desc_dim != world_model.desc_dim:
            raise ValueError(
                f"actor.desc_dim ({actor.desc_dim}) != world_model.desc_dim ({world_model.desc_dim})."
            )
        if uncertainty_source not in {"value", "state_delta", "max", "rms"}:
            raise ValueError("uncertainty_source must be 'value', 'state_delta', 'max', or 'rms'.")
        if uncertainty_source in {"state_delta", "max", "rms"} and world_model.state_delta_anchor is None:
            raise ValueError(
                f"uncertainty_source={uncertainty_source!r} requires world_model.state_delta_anchor to be enabled."
            )

        if isinstance(adapted_niche_value_weight, bool) or not isinstance(
            adapted_niche_value_weight, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"adapted_niche_value_weight must be a finite float >= 0; got {adapted_niche_value_weight!r}."
            )
        eta = float(adapted_niche_value_weight)
        if not math.isfinite(eta) or eta < 0.0:
            raise ValueError(
                f"adapted_niche_value_weight must be a finite float >= 0; got {adapted_niche_value_weight!r}."
            )

        self.actor = actor
        self.world_model = world_model
        self.calibrator = calibrator
        self.archive_descriptors = archive_descriptors.detach()
        self.config = config or AgentConfig()
        self.uncertainty_source = uncertainty_source
        self.nominal_niche = int(nominal_niche)
        self.use_base_on_nominal = bool(use_base_on_nominal)
        self.nominal_policy = nominal_policy
        self.adapted_niche_value_weight: float = eta
        self.tensor_descriptor_fn = tensor_descriptor_fn
        if archive_desc_uncertainty is not None:
            u_desc = archive_desc_uncertainty.detach().to(dtype=torch.float32)
            if u_desc.shape != self.archive_descriptors.shape:
                raise ValueError(
                    f"archive_desc_uncertainty shape {tuple(u_desc.shape)} != "
                    f"archive_descriptors shape {tuple(self.archive_descriptors.shape)}."
                )
            if bool(torch.any(torch.isnan(u_desc)).item()) or bool(torch.any(u_desc < 0.0).item()):
                raise ValueError("archive_desc_uncertainty must be non-NaN and non-negative.")
            self.archive_desc_uncertainty: Tensor | None = u_desc
        else:
            self.archive_desc_uncertainty = None
        self._archive_descs_np: NDArray[np.float64] = (
            self.archive_descriptors.detach().cpu().numpy().astype(np.float64)
        )
        self._archive_u_desc_np: NDArray[np.float64] | None = (
            None
            if self.archive_desc_uncertainty is None
            else self.archive_desc_uncertainty.detach().cpu().numpy().astype(np.float64)
        )
        self._active_constraint_np: NDArray[np.float64] | None = None
        self._active_constraint_t: Tensor | None = None
        self._ep_infeasible_niches: set[int] = set()
        self._constraint_set_step: int = 0

        self._allow_niche_switch = bool(self.config.allow_niche_switch)
        self._allow_system2 = True
        self._use_residual_adapter = bool(self.config.use_residual_adapter)

        if residual_adapter is not None:
            if (
                residual_adapter.state_dim != world_model.state_dim
                or residual_adapter.action_dim != world_model.action_dim
            ):
                raise ValueError(
                    f"residual_adapter dims ({residual_adapter.state_dim}, {residual_adapter.action_dim}) != "
                    f"world_model dims ({world_model.state_dim}, {world_model.action_dim})."
                )
            self.residual_adapter = residual_adapter
        else:
            d_std = (
                world_model.state_delta_anchor.delta_std
                if world_model.state_delta_anchor is not None
                else None
            )
            if self.config.adapter_type == "coupled_ridge":
                self.residual_adapter = CoupledFeatureRidgeAdapter(
                    state_dim=world_model.state_dim,
                    action_dim=world_model.action_dim,
                    buffer_size=self.config.residual_buffer_size,
                    min_steps=self.config.residual_min_steps,
                    ridge_lambda=self.config.ridge_lambda,
                    delta_std=d_std,
                    bias_reg_lambda=max(self.config.residual_bias_reg_lambda, 2.0),
                    clip_sigma=(
                        self.config.residual_bias_clip_sigma
                        if self.config.residual_bias_clip_sigma > 0.0
                        else 2.5
                    ),
                )
            elif self.config.adapter_type == "online_sgd":
                self.residual_adapter = OnlineSGDDynamicsAdapter(
                    state_dim=world_model.state_dim,
                    action_dim=world_model.action_dim,
                    buffer_size=self.config.residual_buffer_size,
                    min_steps=self.config.residual_min_steps,
                    ridge_lambda=self.config.ridge_lambda,
                    delta_std=d_std,
                )
            else:
                self.residual_adapter = ResidualDynamicsAdapter(
                    state_dim=world_model.state_dim,
                    action_dim=world_model.action_dim,
                    buffer_size=self.config.residual_buffer_size,
                    min_steps=self.config.residual_min_steps,
                    ridge_lambda=self.config.ridge_lambda,
                    delta_std=d_std,
                    bias_reg_lambda=self.config.residual_bias_reg_lambda,
                    bias_clip_sigma=self.config.residual_bias_clip_sigma,
                    validate_oos_mse=self.config.adapter_validate_oos_mse,
                )
        self.shift_detector = ShiftDetector(self.config)
        self.tier2_selector = Tier2Selector(archive_descriptors.shape[0], self.config)
        self._active_niche = self.nominal_niche
        self._step = 0
        self._switched_from_nominal = False
        self._prev_mppi_mean: Tensor | None = None
        self._s2_queue: deque[Tensor] = deque()
        self._last_s2_adapted: bool = False
        self._last_alert_td: float | None = None
        self._last_alert_thresh: float | None = None
        self._last_s2_warm_niche: int = self.nominal_niche
        self._force_full_td_details: bool = False
        self._descs_wm_cache: Tensor | None = None
        self._s1_nom_graph: tuple[Any, ...] | None = None
        self._s1_actor_graph: tuple[Any, ...] | None = None
        self._niche_eval_graphs: dict[Any, Any] = {}

    @property
    def _window(self) -> deque[tuple[Tensor, Tensor, float]]:
        return self.shift_detector.window

    @property
    def _dyn_rmse_window(self) -> deque[float]:
        return self.shift_detector.dyn_rmse_window

    @property
    def _ucb_counts(self) -> NDArray[np.float64]:
        return self.tier2_selector.ucb_counts

    @_ucb_counts.setter
    def _ucb_counts(self, value: NDArray[np.float64]) -> None:
        self.tier2_selector.ucb_counts = value

    @property
    def _steps_since_check(self) -> int:
        return self.shift_detector.steps_since_check

    @_steps_since_check.setter
    def _steps_since_check(self, value: int) -> None:
        self.shift_detector.steps_since_check = int(value)

    @property
    def _in_alert(self) -> bool:
        return self.shift_detector.in_alert

    @_in_alert.setter
    def _in_alert(self, value: bool) -> None:
        self.shift_detector.in_alert = bool(value)

    @property
    def _post_switch_clean_windows(self) -> int:
        return self.shift_detector.post_switch_clean_windows

    @_post_switch_clean_windows.setter
    def _post_switch_clean_windows(self, value: int) -> None:
        self.shift_detector.post_switch_clean_windows = int(value)

    @property
    def _cusum_score(self) -> float:
        return self.shift_detector.cusum_score

    @_cusum_score.setter
    def _cusum_score(self, value: float) -> None:
        self.shift_detector.cusum_score = float(value)

    @property
    def _fast_surprise_streak(self) -> int:
        return self.shift_detector.fast_surprise_streak

    @_fast_surprise_streak.setter
    def _fast_surprise_streak(self, value: int) -> None:
        self.shift_detector.fast_surprise_streak = int(value)

    def _archive_descs_for(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        if (
            self._descs_wm_cache is None
            or self._descs_wm_cache.device != device
            or self._descs_wm_cache.dtype != dtype
        ):
            self._descs_wm_cache = self.archive_descriptors.to(device=device, dtype=dtype)
        return self._descs_wm_cache

    def _nominal_policy_module(self) -> nn.Module | None:
        return self.nominal_policy if self.nominal_policy is not None else self.actor.base_policy

    def set_constraint(self, constraint_upper: ArrayLike | Tensor | None) -> None:
        """Set or clear active per-dimension descriptor upper caps c_max (inf = unconstrained)."""
        self._ep_infeasible_niches.clear()
        self._s2_queue.clear()
        self._constraint_set_step = self._step
        if constraint_upper is None:
            self._active_constraint_np = None
            self._active_constraint_t = None
            return
        arr = (
            constraint_upper.detach().cpu().numpy().astype(np.float64).reshape(-1)
            if isinstance(constraint_upper, Tensor)
            else np.asarray(constraint_upper, dtype=np.float64).reshape(-1)
        )
        if arr.size != self.world_model.desc_dim:
            raise ValueError(
                f"constraint_upper must have length {self.world_model.desc_dim}; got {arr.size}."
            )
        if np.any(np.isnan(arr)):
            raise ValueError("constraint_upper must not contain NaN.")
        if not np.any(np.isfinite(arr)):
            self._active_constraint_np = None
            self._active_constraint_t = None
            return
        self._active_constraint_np = arr
        self._active_constraint_t = torch.as_tensor(arr, dtype=torch.float32)

    def _conformal_feasible_mask(self) -> NDArray[np.bool_] | None:
        """Return boolean feasibility mask over archive niches under active c_max, or None."""
        c_max = self._active_constraint_np
        if c_max is None:
            return None
        if self.config.use_conformal_desc_filter and self._archive_u_desc_np is not None:
            upper = self._archive_descs_np + self._archive_u_desc_np
        else:
            upper = self._archive_descs_np
        finite_dims = np.isfinite(c_max)
        if not np.any(finite_dims):
            return None
        mask = np.all(upper[:, finite_dims] <= c_max[None, finite_dims] + 1e-9, axis=-1)
        for bad_idx in self._ep_infeasible_niches:
            if 0 <= bad_idx < mask.size:
                mask[bad_idx] = False
        return mask

    def _check_online_constraint_violation(self, current_state: Tensor) -> bool:
        """Detect online realized w-step descriptor violation under policy shift (Theorem 2)."""
        c_max = self._active_constraint_np
        if (
            c_max is None
            or self.tensor_descriptor_fn is None
            or len(self._window) < self.config.online_window
        ):
            return False
        s_list = [entry[0] for entry in self._window]
        s_list.append(current_state)
        a_list = [entry[1] for entry in self._window]
        s_seq = torch.stack(s_list, dim=0).unsqueeze(0)
        a_seq = torch.stack(a_list, dim=0).unsqueeze(0)
        d_real = self.tensor_descriptor_fn(s_seq, a_seq)[0].detach().cpu().numpy().astype(np.float64)
        finite_dims = np.isfinite(c_max)
        return bool(np.any(d_real[finite_dims] > c_max[finite_dims] + 1e-6))

    def reset_episode(self, initial_niche: int | None = None) -> None:
        niche = self.nominal_niche if initial_niche is None else int(initial_niche)
        if not 0 <= niche < self.archive_descriptors.shape[0]:
            raise ValueError(
                f"initial_niche {niche} out of range [0, {self.archive_descriptors.shape[0]})."
            )
        self.shift_detector.reset()
        self.residual_adapter.reset()
        self.tier2_selector.reset()
        self._active_niche = niche
        self._step = 0
        self._switched_from_nominal = False
        self._prev_mppi_mean = None
        self._s2_queue.clear()
        self._last_s2_adapted = False
        self._last_alert_td = None
        self._last_alert_thresh = None
        self._last_s2_warm_niche = niche
        self._active_constraint_np = None
        self._active_constraint_t = None
        self._ep_infeasible_niches.clear()
        self._constraint_set_step = 0

    def observe_transition(self, state: Tensor, action: Tensor, reward: float, next_state: Tensor) -> None:
        """Record one executed real transition into the TD window and residual adapter buffer."""
        reward_f = float(reward)
        if not math.isfinite(reward_f):
            raise ValueError(f"reward must be finite; got {reward}.")
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        anchor = self.world_model.state_delta_anchor
        req_fin = anchor is None
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype, require_finite=req_fin)
        a = _align_flat_tensor(action, self.world_model.action_dim, "action", wm_device, wm_dtype, require_finite=req_fin)
        ns = _align_flat_tensor(
            next_state, self.world_model.state_dim, "next_state", wm_device, wm_dtype, require_finite=req_fin
        )
        residual, nom_delta, step_rmse, finite_ok = _observe_dyn_step_fast(self.world_model, s, a, ns)
        if not finite_ok:
            raise ValueError("Non-finite state, action, next_state, residual, or nominal delta in observe_transition.")
        self.shift_detector.record_step(s, a, reward_f)

        self.residual_adapter.add(
            s,
            a,
            residual,
            nom_delta=nom_delta if anchor is not None else None,
            raw_reward=reward_f if self._use_residual_adapter else None,
            world_model=self.world_model if self._use_residual_adapter else None,
            _skip_finite_check=True,
        )
        if anchor is not None and step_rmse is not None:
            w = self.config.online_window
            step_thr = (
                self.calibrator.get_table(w).step_dyn_rmse_threshold
                if w in self.calibrator.horizons
                else None
            )
            self.shift_detector.record_step_rmse(step_rmse, step_thr)

    def _select_raw_spread(self, value_spread: Tensor, state_delta_spread: Tensor | None) -> np.ndarray:
        val_np = value_spread.detach().cpu().numpy()
        dyn_np = None if state_delta_spread is None else state_delta_spread.detach().cpu().numpy()
        return self.calibrator.combine_spreads(
            self.config.online_window, val_np, dyn_np, self.uncertainty_source
        )

    def _call_actor(self, z: Tensor, desc: Tensor, state: Tensor | None = None) -> Tensor:
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        a_device, a_dtype = _module_device_dtype(self.actor)
        if a_device is not None and a_dtype is not None and (z.device != a_device or z.dtype != a_dtype):
            z_in = z.to(device=a_device, dtype=a_dtype)
            d_in = desc.to(device=a_device, dtype=a_dtype)
            s_in = None if state is None else state.to(device=a_device, dtype=a_dtype)
            act = self.actor(z_in, d_in, state=s_in) if s_in is not None else self.actor(z_in, d_in)
        else:
            act = self.actor(z, desc, state=state) if state is not None else self.actor(z, desc)
        return act if (act.device == wm_device and act.dtype == wm_dtype) else act.to(device=wm_device, dtype=wm_dtype)

    def _call_base_policy(self, z: Tensor, state: Tensor | None = None) -> Tensor:
        base_mod = self._nominal_policy_module()
        if base_mod is None:
            raise RuntimeError("nominal_policy and actor.base_policy are both None; cannot compute base policy action.")
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        bp_dev, bp_dt = _module_device_dtype(base_mod)
        use_raw = state is not None and getattr(base_mod, "uses_raw_state", False)
        with torch.no_grad():
            if bp_dev is not None and bp_dt is not None:
                if use_raw:
                    assert state is not None
                    s_in = state if (state.device == bp_dev and state.dtype == bp_dt) else state.to(device=bp_dev, dtype=bp_dt)
                    z_in = z if (z.device == bp_dev and z.dtype == bp_dt) else z.to(device=bp_dev, dtype=bp_dt)
                    act = base_mod(z_in, state=s_in)
                else:
                    z_in = z if (z.device == bp_dev and z.dtype == bp_dt) else z.to(device=bp_dev, dtype=bp_dt)
                    act = base_mod(z_in)
            else:
                act = base_mod(z, state=state) if use_raw else base_mod(z)
        act = torch.clamp(act, -self.actor.action_scale, self.actor.action_scale)
        return act if (act.device == wm_device and act.dtype == wm_dtype) else act.to(device=wm_device, dtype=wm_dtype)

    def _system1_action(self, state: Tensor, niche_idx: int) -> Tensor:
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype)
        base_mod = self._nominal_policy_module()
        use_nom_base = self.use_base_on_nominal and base_mod is not None and niche_idx == self.nominal_niche

        if use_nom_base:
            assert base_mod is not None
            uses_raw = bool(getattr(base_mod, "uses_raw_state", False))
            if _can_use_cuda_graph(wm_device, wm_dtype, self.world_model if not uses_raw else None, base_mod):
                key = (
                    _module_graph_version(self.world_model) if not uses_raw else 0,
                    _module_graph_version(base_mod),
                    uses_raw,
                    wm_device,
                    wm_dtype,
                )
                if self._s1_nom_graph is None or self._s1_nom_graph[0] != key:
                    buf_s = torch.zeros((1, self.world_model.state_dim), device=wm_device, dtype=wm_dtype)
                    buf_act = torch.zeros((self.world_model.action_dim,), device=wm_device, dtype=wm_dtype)
                    scale = self.actor.action_scale

                    def _body() -> None:
                        if uses_raw:
                            act_g = torch.clamp(base_mod(buf_s, state=buf_s), -scale, scale)
                        else:
                            z_g = self.world_model.encode(buf_s, detach=True)
                            act_g = torch.clamp(base_mod(z_g), -scale, scale)
                        buf_act.copy_(act_g.squeeze(0))

                    graph = _capture_cuda_graph(wm_device, _body)
                    self._s1_nom_graph = (key, graph, buf_s, buf_act)
                _, graph, buf_s, buf_act = self._s1_nom_graph
                buf_s[0].copy_(s)
                graph.replay()
                return buf_act.clone()
            s_in = s.unsqueeze(0)
            if uses_raw:
                return self._call_base_policy(s_in, state=s_in).squeeze(0)
            z = self.world_model.encode(s_in, detach=True)
            return self._call_base_policy(z, state=s_in).squeeze(0)

        descs_wm = self._archive_descs_for(wm_device, wm_dtype)
        desc = descs_wm[niche_idx]
        if _can_use_cuda_graph(wm_device, wm_dtype, self.world_model, self.actor, getattr(self.actor, "base_policy", None)):
            key = (
                _module_graph_version(self.world_model),
                _module_graph_version(self.actor),
                _module_graph_version(getattr(self.actor, "base_policy", None)),
                wm_device,
                wm_dtype,
            )
            if self._s1_actor_graph is None or self._s1_actor_graph[0] != key:
                buf_s = torch.zeros((1, self.world_model.state_dim), device=wm_device, dtype=wm_dtype)
                buf_desc = torch.zeros((1, self.world_model.desc_dim), device=wm_device, dtype=wm_dtype)
                buf_act = torch.zeros((self.world_model.action_dim,), device=wm_device, dtype=wm_dtype)

                def _body() -> None:
                    z_g = self.world_model.encode(buf_s, detach=True)
                    buf_act.copy_(self.actor(z_g, buf_desc, state=buf_s).squeeze(0))

                graph = _capture_cuda_graph(wm_device, _body)
                self._s1_actor_graph = (key, graph, buf_s, buf_desc, buf_act)
            _, graph, buf_s, buf_desc, buf_act = self._s1_actor_graph
            buf_s[0].copy_(s)
            buf_desc[0].copy_(desc)
            graph.replay()
            return buf_act.clone()

        s_in = s.unsqueeze(0)
        z = self.world_model.encode(s_in, detach=True)
        return self._call_actor(z, desc.unsqueeze(0), state=s_in).squeeze(0)

    @torch.no_grad()
    def _compute_adapted_window_td_details(
        self, current_state: Tensor
    ) -> tuple[float, float, float, float, float, float | None] | None:
        """Compute w-step TD residual using the residual-adapted world model for switched backup niches."""
        anchor = self.world_model.state_delta_anchor
        w = self.config.online_window
        if (
            anchor is None
            or len(self._window) < w
            or not (self._use_residual_adapter and self.residual_adapter.is_ready and self.residual_adapter.fit())
        ):
            return None
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        cur_s = _align_flat_tensor(
            current_state, self.world_model.state_dim, "current_state", wm_device, wm_dtype
        )
        descs_wm = self._archive_descs_for(wm_device, wm_dtype)
        desc = descs_wm[self._active_niche].reshape(1, -1)
        k = self.world_model.config.ensemble_size
        obs_std = anchor.obs_std.to(device=wm_device, dtype=wm_dtype)
        spread_w = anchor.spread_weights.to(device=wm_device, dtype=wm_dtype)
        reward_offset = self.residual_adapter.predict_reward_offset() if self.config.mppi_reward_adapt else 0.0
        start_s = _align_flat_tensor(self._window[0][0], self.world_model.state_dim, "window[0][0]", wm_device, wm_dtype)
        gamma_f = float(self.config.gamma)

        g_obs = 0.0
        factor_obs = 1.0
        win_actions: list[Tensor] = []
        for _, raw_act, rew in self._window:
            win_actions.append(_align_flat_tensor(raw_act, self.world_model.action_dim, "window_action", wm_device, wm_dtype))
            g_obs += factor_obs * rew
            factor_obs *= gamma_f
        actions_t = torch.stack(win_actions, dim=0)

        use_graph = (
            _can_use_cuda_graph(wm_device, wm_dtype, self.world_model, anchor)
            and self.residual_adapter._affine_gain is not None
            and self.residual_adapter._affine_bias is not None
        )
        if use_graph:
            cache = _get_wm_graph_cache(self.world_model)
            key = ("td_adp", _module_graph_version(self.world_model), w, gamma_f, wm_device, wm_dtype)
            runner = cache.get(key)
            if runner is None:
                buf_start_s = torch.zeros((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                buf_actions = torch.zeros((w, self.world_model.action_dim), device=wm_device, dtype=wm_dtype)
                buf_cur_s = torch.zeros((1, self.world_model.state_dim), device=wm_device, dtype=wm_dtype)
                buf_desc = torch.zeros((1, self.world_model.desc_dim), device=wm_device, dtype=wm_dtype)
                buf_g = torch.ones((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                buf_b = torch.zeros((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                buf_rew_off = torch.zeros((), device=wm_device, dtype=wm_dtype)
                buf_out = torch.zeros((4,), device=wm_device, dtype=wm_dtype)

                def _body() -> None:
                    cur_s_k = buf_start_s.view(1, 1, -1).expand(k, 1, -1)
                    head_ret: Tensor | None = None
                    spreads_g: list[Tensor] = []
                    fac = 1.0
                    for step_i in range(w):
                        act_k = buf_actions[step_i].view(1, 1, -1).expand(k, 1, -1)
                        z_k = self.world_model.encode(cur_s_k, detach=True)
                        step_r = self.world_model.predict_rewards_k(z_k, act_k) + buf_rew_off
                        head_ret = step_r if step_i == 0 else (head_ret + fac * step_r)  # type: ignore[operator]
                        deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
                        cur_s_k = cur_s_k + (buf_g * deltas_k + buf_b)
                        spreads_g.append(
                            ((cur_s_k / anchor.obs_std).std(dim=0, unbiased=False) * anchor.spread_weights).sum(dim=-1)
                        )
                        fac *= gamma_f
                    assert head_ret is not None
                    final_z_k = self.world_model.encode(cur_s_k, detach=True)
                    desc_k = buf_desc.unsqueeze(0).expand(k, -1, -1)
                    head_ret = head_ret + fac * self.world_model.predict_values_k(final_z_k, desc_k)
                    v_now_g = self.world_model.mean_value(buf_cur_s, buf_desc).reshape(())
                    buf_out[0].copy_(v_now_g)
                    buf_out[1].copy_(head_ret.mean())
                    buf_out[2].copy_(head_ret.std(dim=0, unbiased=False).reshape(()))
                    buf_out[3].copy_(torch.stack(spreads_g, dim=0).mean(dim=0).reshape(()))

                graph = _capture_cuda_graph(wm_device, _body)
                runner = (graph, buf_start_s, buf_actions, buf_cur_s, buf_desc, buf_g, buf_b, buf_rew_off, buf_out)
                cache[key] = runner

            graph, buf_start_s, buf_actions, buf_cur_s, buf_desc, buf_g, buf_b, buf_rew_off, buf_out = runner
            assert self.residual_adapter._affine_gain is not None
            assert self.residual_adapter._affine_bias is not None
            buf_start_s.copy_(start_s)
            buf_actions.copy_(actions_t)
            buf_cur_s[0].copy_(cur_s)
            buf_desc.copy_(desc)
            buf_g.copy_(self.residual_adapter._affine_gain)
            buf_b.copy_(self.residual_adapter._affine_bias)
            buf_rew_off.fill_(float(reward_offset))
            graph.replay()
            v_now, pred_return, val_f, dyn_f = buf_out.cpu().tolist()
            raw_td_residual = abs(pred_return - (g_obs + factor_obs * v_now))
            raw_spread = self.calibrator.combine_spreads(
                w, np.array([val_f], dtype=np.float32), np.array([dyn_f], dtype=np.float32), self.uncertainty_source
            )
            threshold = float(self.calibrator.scale(w, np.array([pred_return]), raw_spread)[0])
            mean_dyn_rmse = (
                sum(self._dyn_rmse_window) / len(self._dyn_rmse_window)
                if len(self._dyn_rmse_window) == w
                else None
            )
            return raw_td_residual, threshold, pred_return, raw_td_residual, float(raw_spread[0]), mean_dyn_rmse

        cur_s_k = start_s.view(1, 1, -1).expand(k, 1, -1)
        head_returns: Tensor | None = None
        spreads: list[Tensor] = []
        factor = 1.0
        for step_i in range(w):
            act_k = actions_t[step_i].view(1, 1, -1).expand(k, 1, -1)
            z_k = self.world_model.encode(cur_s_k, detach=True)
            step_r = self.world_model.predict_rewards_k(z_k, act_k) + reward_offset
            head_returns = step_r if step_i == 0 else (head_returns + factor * step_r)  # type: ignore[operator]
            deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
            cur_s_k = cur_s_k + self.residual_adapter.apply_dynamics_correction(deltas_k, cur_s_k, act_k)
            spreads.append(((cur_s_k / obs_std).std(dim=0, unbiased=False) * spread_w).sum(dim=-1))
            factor *= gamma_f

        assert head_returns is not None
        final_z_k = self.world_model.encode(cur_s_k, detach=True)
        desc_k = desc.unsqueeze(0).expand(k, -1, -1)
        head_returns = head_returns + factor * self.world_model.predict_values_k(final_z_k, desc_k)

        v_now_t = self.world_model.mean_value(cur_s.unsqueeze(0), desc).reshape(())
        val_spread_t = head_returns.std(dim=0, unbiased=False).reshape(())
        dyn_spread_t = torch.stack(spreads, dim=0).mean(dim=0).reshape(())
        v_now, pred_return, val_f, dyn_f = torch.stack(
            [v_now_t, head_returns.mean(), val_spread_t, dyn_spread_t]
        ).cpu().tolist()
        raw_td_residual = abs(pred_return - (g_obs + factor_obs * v_now))
        raw_spread = self.calibrator.combine_spreads(
            w, np.array([val_f], dtype=np.float32), np.array([dyn_f], dtype=np.float32), self.uncertainty_source
        )
        threshold = float(self.calibrator.scale(w, np.array([pred_return]), raw_spread)[0])
        mean_dyn_rmse = (
            sum(self._dyn_rmse_window) / len(self._dyn_rmse_window)
            if len(self._dyn_rmse_window) == w
            else None
        )
        return raw_td_residual, threshold, pred_return, raw_td_residual, float(raw_spread[0]), mean_dyn_rmse

    @torch.no_grad()
    def _compute_td_residual_details(
        self, current_state: Tensor
    ) -> tuple[float, float, float, float, float, float | None] | None:
        if self._active_niche != self.nominal_niche:
            adapted_details = self._compute_adapted_window_td_details(current_state)
            if adapted_details is not None:
                return adapted_details
        if (
            self.config.detector_mode == "conformal_dyn"
            and self._active_niche == self.nominal_niche
            and self.world_model.state_delta_anchor is not None
            and not self._force_full_td_details
        ):
            w = self.config.online_window
            pred_return = compute_window_pred_return(
                world_model=self.world_model,
                window=self._window,
                descriptor=self.archive_descriptors[self._active_niche],
                config=self.config,
            )
            if pred_return is None:
                return None
            mean_dyn_rmse = (
                sum(self._dyn_rmse_window) / len(self._dyn_rmse_window)
                if len(self._dyn_rmse_window) == w
                else None
            )
            return 0.0, 0.0, pred_return, 0.0, 0.0, mean_dyn_rmse
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        cur_s = _align_flat_tensor(
            current_state, self.world_model.state_dim, "current_state", wm_device, wm_dtype
        )
        details = _compute_window_td_details(
            world_model=self.world_model,
            calibrator=self.calibrator,
            window=self._window,
            descriptor=self.archive_descriptors[self._active_niche],
            current_state=cur_s,
            config=self.config,
            uncertainty_source=self.uncertainty_source,
        )
        if details is None:
            return None
        raw_td_residual, threshold, pred_return, raw_spread_scalar = details
        td_residual = raw_td_residual
        w = self.config.online_window
        table = self.calibrator.get_table(w)
        mean_dyn_rmse_full: float | None = None
        if self.world_model.state_delta_anchor is not None and len(self._dyn_rmse_window) == w:
            mean_dyn_rmse_full = sum(self._dyn_rmse_window) / len(self._dyn_rmse_window)
            dyn_thr = table.dyn_rmse_threshold_for_pred(pred_return)
            if (
                self._active_niche == self.nominal_niche
                and dyn_thr is not None
                and mean_dyn_rmse_full > dyn_thr
            ):
                td_residual = max(td_residual, threshold * (mean_dyn_rmse_full / dyn_thr))
        return td_residual, threshold, pred_return, raw_td_residual, raw_spread_scalar, mean_dyn_rmse_full

    @torch.no_grad()
    def compute_td_residual(self, current_state: Tensor) -> tuple[float, float] | None:
        """Return (r_t, calibrated_threshold) once w executed transitions are buffered."""
        self._force_full_td_details = True
        try:
            details = self._compute_td_residual_details(current_state)
        finally:
            self._force_full_td_details = False
        if details is None:
            return None
        return details[0], details[1]

    @torch.no_grad()
    def _evaluate_niche_batch(
        self,
        s: Tensor,
        descs: Tensor,
        nom_pos: int,
        *,
        dynamic_descs: bool,
        graph_tag: str,
        allow_prune: bool,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate a batch of archive descriptors over w (or 2w adapted) steps in one rollout pass."""
        wm_device, wm_dtype = s.device, s.dtype
        w = self.config.online_window
        num_batch = int(descs.shape[0])
        base_mod = self._nominal_policy_module()
        use_base_nominal = self.use_base_on_nominal and base_mod is not None and nom_pos >= 0
        anchor = self.world_model.state_delta_anchor

        if anchor is not None:
            k = self.world_model.config.ensemble_size
            adapted = bool(
                self._use_residual_adapter and self.residual_adapter.is_ready and self.residual_adapter.fit()
            )
            sel_horizon = 2 * w if adapted else w
            gamma_f = float(self.config.gamma)
            eta = self.adapted_niche_value_weight
            use_state_val = (
                self.world_model.use_state_anchored_value_spread(w)
                if hasattr(self.world_model, "use_state_anchored_value_spread")
                else True
            )
            mlp_src = (
                self.residual_adapter.static_mlp_buffers()
                if (adapted and hasattr(self.residual_adapter, "static_mlp_buffers"))
                else None
            )
            affine_ready = (
                adapted
                and self.residual_adapter._affine_gain is not None
                and self.residual_adapter._affine_bias is not None
            )
            use_graph = (
                _can_use_cuda_graph(
                    wm_device,
                    wm_dtype,
                    self.world_model,
                    anchor,
                    self.actor,
                    getattr(self.actor, "base_policy", None),
                    base_mod if use_base_nominal else None,
                )
                and (not adapted or affine_ready or mlp_src is not None)
            )
            if use_graph:
                mlp_hdim = int(mlp_src[0].shape[0]) if mlp_src is not None else None
                key = (
                    graph_tag,
                    _module_graph_version(self.world_model),
                    _module_graph_version(self.actor),
                    _module_graph_version(getattr(self.actor, "base_policy", None)),
                    _module_graph_version(base_mod) if use_base_nominal else 0,
                    adapted,
                    eta,
                    use_state_val,
                    num_batch,
                    nom_pos,
                    w,
                    gamma_f,
                    wm_device,
                    wm_dtype,
                    mlp_hdim,
                )
                runner = self._niche_eval_graphs.get(key)
                if runner is None:
                    if len(self._niche_eval_graphs) >= 12:
                        self._niche_eval_graphs.clear()
                    ds_w = self.world_model.state_dim
                    da_w = self.world_model.action_dim
                    buf_s = torch.zeros((ds_w,), device=wm_device, dtype=wm_dtype)
                    buf_descs = (
                        torch.zeros((num_batch, self.world_model.desc_dim), device=wm_device, dtype=wm_dtype)
                        if dynamic_descs
                        else descs
                    )
                    buf_g = torch.ones((ds_w,), device=wm_device, dtype=wm_dtype)
                    buf_b = torch.zeros((ds_w,), device=wm_device, dtype=wm_dtype)
                    buf_out = torch.zeros((4, num_batch), device=wm_device, dtype=wm_dtype)
                    const_ones_g = torch.ones((ds_w,), device=wm_device, dtype=wm_dtype)
                    const_zeros_b = torch.zeros((ds_w,), device=wm_device, dtype=wm_dtype)
                    niche_mlp_bufs: tuple[Tensor, ...] | None = None
                    if mlp_hdim is not None:
                        in_m = ds_w + da_w
                        niche_mlp_bufs = (
                            torch.zeros((mlp_hdim, in_m), device=wm_device, dtype=wm_dtype),
                            torch.zeros((mlp_hdim,), device=wm_device, dtype=wm_dtype),
                            torch.zeros((ds_w, mlp_hdim), device=wm_device, dtype=wm_dtype),
                            torch.zeros((ds_w,), device=wm_device, dtype=wm_dtype),
                            torch.zeros((in_m,), device=wm_device, dtype=wm_dtype),
                            torch.ones((in_m,), device=wm_device, dtype=wm_dtype),
                            torch.ones((ds_w,), device=wm_device, dtype=wm_dtype),
                            torch.ones((ds_w,), device=wm_device, dtype=wm_dtype),
                        )
                    desc_k_static = None if dynamic_descs else descs.unsqueeze(0).expand(k, -1, -1)
                    fwd_emb_fn = None if dynamic_descs else getattr(self.actor, "forward_with_desc_embed", None)
                    desc_emb_static = (
                        self.actor.desc_embed(descs).detach()
                        if (fwd_emb_fn is not None and hasattr(self.actor, "desc_embed"))
                        else None
                    )
                    nom_uses_raw = bool(use_base_nominal and getattr(base_mod, "uses_raw_state", False))
                    act_scale = self.actor.action_scale
                    horizon_share = max(1.0 - (gamma_f ** sel_horizon), 1e-3)

                    def _body() -> None:
                        desc_k_w = (
                            buf_descs.unsqueeze(0).expand(k, -1, -1)
                            if desc_k_static is None
                            else desc_k_static
                        )
                        cur_s_k = buf_s.view(1, 1, -1).expand(k, num_batch, -1)
                        z0_k = self.world_model.encode(buf_s.view(1, -1), detach=True).view(1, 1, -1).expand(
                            k, num_batch, -1
                        )
                        head_ret: Tensor | None = None
                        spreads_g: list[Tensor] = []
                        w_head_ret: Tensor | None = None
                        w_state_sp: Tensor | None = None
                        w_z_k_cached: Tensor | None = None
                        lat_z_k = (
                            None
                            if use_state_val
                            else self.world_model.encode_k(buf_s.unsqueeze(0)).expand(k, num_batch, -1)
                        )
                        lat_head_ret: Tensor | None = None
                        fac = 1.0
                        for step_idx in range(sel_horizon):
                            if step_idx == 0:
                                cur_z_k = z0_k
                            elif step_idx == w and w_z_k_cached is not None:
                                cur_z_k = w_z_k_cached
                            else:
                                cur_z_k = self.world_model.encode(cur_s_k, detach=True)
                            cur_s_mean = cur_s_k.mean(dim=0)
                            cur_z_mean = cur_z_k.mean(dim=0)
                            if fwd_emb_fn is not None and desc_emb_static is not None:
                                act = fwd_emb_fn(cur_z_mean, desc_emb_static, state=cur_s_mean)
                            else:
                                act = self.actor(cur_z_mean, buf_descs, state=cur_s_mean)
                            if use_base_nominal:
                                assert base_mod is not None
                                if nom_uses_raw:
                                    s_nom = cur_s_mean[nom_pos : nom_pos + 1]
                                    base_act = torch.clamp(base_mod(s_nom, state=s_nom), -act_scale, act_scale)
                                else:
                                    z_nom = cur_z_mean[nom_pos : nom_pos + 1]
                                    base_act = torch.clamp(base_mod(z_nom), -act_scale, act_scale)
                                act = act.clone()
                                act[nom_pos] = base_act.squeeze(0)
                            act_k = act.unsqueeze(0).expand(k, -1, -1)
                            step_r = self.world_model.predict_rewards_k(cur_z_k, act_k)
                            head_ret = step_r if step_idx == 0 else (head_ret + fac * step_r)  # type: ignore[operator]
                            if not use_state_val and step_idx < w:
                                assert lat_z_k is not None
                                lat_r = self.world_model.predict_rewards_k(lat_z_k, act_k)
                                lat_head_ret = lat_r if step_idx == 0 else (lat_head_ret + fac * lat_r)  # type: ignore[operator]
                                lat_z_k = lat_z_k + self.world_model.dynamics_heads(torch.cat([lat_z_k, act_k], dim=-1))
                            deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
                            if niche_mlp_bufs is not None:
                                w1, b1, w2, b2, in_mean, in_std, out_scale, clip_half = niche_mlp_bufs
                                x_raw = torch.cat([cur_s_k, act_k], dim=-1)
                                x_norm = torch.clamp((x_raw - in_mean) / in_std, -10.0, 10.0)
                                corr = torch.clamp(
                                    F.linear(F.silu(F.linear(x_norm, w1, b1)), w2, b2) * out_scale,
                                    -clip_half,
                                    clip_half,
                                )
                                cur_s_k = cur_s_k + deltas_k + corr
                            else:
                                cur_s_k = cur_s_k + (buf_g * deltas_k + buf_b)
                            if step_idx < w:
                                spreads_g.append(
                                    ((cur_s_k / anchor.obs_std).std(dim=0, unbiased=False) * anchor.spread_weights).sum(
                                        dim=-1
                                    )
                                )
                            fac *= gamma_f
                            if step_idx == w - 1:
                                w_z_k_cached = self.world_model.encode(cur_s_k, detach=True)
                                assert head_ret is not None
                                w_head_ret = head_ret + fac * self.world_model.predict_values_k(w_z_k_cached, desc_k_w)
                                w_state_sp = torch.stack(spreads_g, dim=0).mean(dim=0)
                                if not use_state_val:
                                    assert lat_z_k is not None
                                    assert lat_head_ret is not None
                                    lat_head_ret = lat_head_ret + fac * self.world_model.predict_values_k(
                                        lat_z_k, desc_k_w
                                    )
                        assert head_ret is not None
                        assert w_head_ret is not None
                        assert w_state_sp is not None
                        if adapted:
                            if eta == 0.0:
                                head_ret = head_ret / horizon_share
                            else:
                                end_z_k = self.world_model.encode(cur_s_k, detach=True)
                                head_ret = head_ret + (eta * fac) * self.world_model.predict_values_k(
                                    end_z_k, desc_k_w
                                )
                        else:
                            head_ret = w_head_ret
                        w_cal_ret = w_head_ret if use_state_val else lat_head_ret
                        assert w_cal_ret is not None
                        buf_out[0].copy_(head_ret.mean(dim=0))
                        buf_out[1].copy_(w_cal_ret.mean(dim=0))
                        buf_out[2].copy_(w_cal_ret.std(dim=0, unbiased=False))
                        buf_out[3].copy_(w_state_sp)

                    graph = _capture_cuda_graph(wm_device, _body)
                    runner = (
                        graph,
                        buf_s,
                        buf_descs,
                        buf_g,
                        buf_b,
                        buf_out,
                        niche_mlp_bufs,
                        const_ones_g,
                        const_zeros_b,
                        desc_k_static,
                        desc_emb_static,
                    )
                    self._niche_eval_graphs[key] = runner

                (
                    graph,
                    buf_s,
                    buf_descs,
                    buf_g,
                    buf_b,
                    buf_out,
                    niche_mlp_bufs,
                    const_ones_g,
                    const_zeros_b,
                    _keep_desc_k,
                    _keep_desc_emb,
                ) = runner
                buf_s.copy_(s)
                if dynamic_descs:
                    buf_descs.copy_(descs)
                if mlp_src is not None and niche_mlp_bufs is not None:
                    for dst_b, src_b in zip(niche_mlp_bufs, mlp_src, strict=True):
                        dst_b.copy_(src_b)
                elif affine_ready:
                    assert self.residual_adapter._affine_gain is not None
                    assert self.residual_adapter._affine_bias is not None
                    buf_g.copy_(self.residual_adapter._affine_gain)
                    buf_b.copy_(self.residual_adapter._affine_bias)
                else:
                    buf_g.copy_(const_ones_g)
                    buf_b.copy_(const_zeros_b)
                graph.replay()
                out_np = buf_out.cpu().numpy()
                q_np = out_np[0].astype(np.float64)
                w_mean_np = out_np[1].astype(np.float64)
                raw_spread = self.calibrator.combine_spreads(w, out_np[2], out_np[3], self.uncertainty_source)
                u_cal = self.calibrator.scale(w, w_mean_np, raw_spread)
                return q_np, u_cal

            cur_s_k = s.view(1, 1, -1).expand(k, num_batch, -1)
            z0_k = self.world_model.encode(s.view(1, -1), detach=True).view(1, 1, -1).expand(k, num_batch, -1)
            desc_k_w = descs.unsqueeze(0).expand(k, -1, -1)
            fwd_emb_eager = None if dynamic_descs else getattr(self.actor, "forward_with_desc_embed", None)
            desc_emb_eager = (
                self.actor.desc_embed(descs).detach()
                if (fwd_emb_eager is not None and hasattr(self.actor, "desc_embed"))
                else None
            )
            head_returns: Tensor | None = None
            spreads: list[Tensor] = []
            w_head_returns: Tensor | None = None
            w_state_spread: Tensor | None = None
            w_z_k_cached: Tensor | None = None
            lat_z_k = (
                None
                if use_state_val
                else self.world_model.encode_k(s.unsqueeze(0)).expand(k, num_batch, -1)
            )
            lat_head_returns: Tensor | None = None
            obs_std = anchor.obs_std.to(device=wm_device, dtype=wm_dtype)
            spread_w = anchor.spread_weights.to(device=wm_device, dtype=wm_dtype)
            active_idx: Tensor | None = None
            cur_descs = descs
            cur_desc_emb = desc_emb_eager
            cur_nom_pos = nom_pos
            factor = 1.0
            for step_idx in range(sel_horizon):
                if step_idx == 0:
                    cur_z_k = z0_k
                elif step_idx == w and w_z_k_cached is not None:
                    cur_z_k = w_z_k_cached
                else:
                    cur_z_k = self.world_model.encode(cur_s_k, detach=True)
                cur_s_mean = cur_s_k.mean(dim=0)
                cur_z_mean = cur_z_k.mean(dim=0)
                if fwd_emb_eager is not None and cur_desc_emb is not None:
                    act = fwd_emb_eager(cur_z_mean, cur_desc_emb, state=cur_s_mean)
                else:
                    act = self._call_actor(cur_z_mean, cur_descs, state=cur_s_mean)
                if use_base_nominal and cur_nom_pos >= 0:
                    base_act = self._call_base_policy(
                        cur_z_mean[cur_nom_pos : cur_nom_pos + 1],
                        state=cur_s_mean[cur_nom_pos : cur_nom_pos + 1],
                    )
                    act = act.clone()
                    act[cur_nom_pos] = base_act.squeeze(0)
                act_k = act.unsqueeze(0).expand(k, -1, -1)
                step_r = self.world_model.predict_rewards_k(cur_z_k, act_k)
                head_returns = step_r if step_idx == 0 else (head_returns + factor * step_r)  # type: ignore[operator]
                if not use_state_val and step_idx < w:
                    assert lat_z_k is not None
                    lat_r = self.world_model.predict_rewards_k(lat_z_k, act_k)
                    lat_head_returns = lat_r if step_idx == 0 else (lat_head_returns + factor * lat_r)  # type: ignore[operator]
                    lat_z_k = lat_z_k + self.world_model.dynamics_heads(torch.cat([lat_z_k, act_k], dim=-1))
                deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
                if adapted:
                    cur_s_k = cur_s_k + self.residual_adapter.apply_dynamics_correction(
                        deltas_k, cur_s_k, act_k
                    )
                else:
                    cur_s_k = cur_s_k + deltas_k
                if step_idx < w:
                    spreads.append(((cur_s_k / obs_std).std(dim=0, unbiased=False) * spread_w).sum(dim=-1))
                factor *= gamma_f
                if step_idx == w - 1:
                    w_z_k_cached = self.world_model.encode(cur_s_k, detach=True)
                    assert head_returns is not None
                    w_head_returns = head_returns + factor * self.world_model.predict_values_k(w_z_k_cached, desc_k_w)
                    w_state_spread = torch.stack(spreads, dim=0).mean(dim=0)
                    if not use_state_val:
                        assert lat_z_k is not None
                        assert lat_head_returns is not None
                        lat_head_returns = lat_head_returns + factor * self.world_model.predict_values_k(
                            lat_z_k, desc_k_w
                        )
                    prune_k = self.config.tier2_prune_top_k
                    if allow_prune and adapted and sel_horizon > w and prune_k > 0 and num_batch > prune_k + 1:
                        w_scores = head_returns.mean(dim=0)
                        top_k = min(max(prune_k, 2), num_batch)
                        top_indices = torch.topk(w_scores, k=top_k, largest=True).indices.tolist()
                        keep_set = {self.nominal_niche, self._active_niche}
                        keep_list = sorted(keep_set.union(top_indices))
                        active_idx = torch.tensor(keep_list, device=wm_device, dtype=torch.long)
                        cur_s_k = cur_s_k.index_select(1, active_idx)
                        w_z_k_cached = w_z_k_cached.index_select(1, active_idx)
                        head_returns = head_returns.index_select(1, active_idx)
                        cur_descs = descs.index_select(0, active_idx)
                        if desc_emb_eager is not None:
                            cur_desc_emb = desc_emb_eager.index_select(0, active_idx)
                        cur_nom_pos = keep_list.index(self.nominal_niche)

            assert head_returns is not None
            assert w_head_returns is not None
            assert w_state_spread is not None
            if adapted:
                if eta == 0.0:
                    horizon_share = max(1.0 - (gamma_f ** sel_horizon), 1e-3)
                    head_returns = head_returns / horizon_share
                else:
                    end_z_k = self.world_model.encode(cur_s_k, detach=True)
                    end_desc_k = cur_descs.unsqueeze(0).expand(k, -1, -1)
                    head_returns = head_returns + (eta * factor) * self.world_model.predict_values_k(
                        end_z_k, end_desc_k
                    )
                if active_idx is not None:
                    q_full = torch.full((num_batch,), -math.inf, device=wm_device, dtype=wm_dtype)
                    q_full.index_copy_(0, active_idx, head_returns.mean(dim=0))
                    q_mean_t = q_full
                else:
                    q_mean_t = head_returns.mean(dim=0)
            else:
                q_mean_t = w_head_returns.mean(dim=0)

            w_cal_returns = w_head_returns if use_state_val else lat_head_returns
            assert w_cal_returns is not None
            packed = torch.stack(
                [q_mean_t, w_cal_returns.mean(dim=0), w_cal_returns.std(dim=0, unbiased=False), w_state_spread],
                dim=0,
            ).cpu().numpy()
            q_np = packed[0].astype(np.float64)
            w_mean_np = packed[1].astype(np.float64)
            raw_spread = self.calibrator.combine_spreads(w, packed[2], packed[3], self.uncertainty_source)
            u_cal = self.calibrator.scale(w, w_mean_np, raw_spread)
            return q_np, u_cal

        cur_z = self.world_model.encode(s.unsqueeze(0), detach=True).expand(num_batch, -1)
        actions_list: list[Tensor] = []
        s_step0 = s.unsqueeze(0).expand(num_batch, -1)
        for step in range(w):
            step_s = s_step0 if step == 0 else None
            act = self._call_actor(cur_z, descs, state=step_s)
            if use_base_nominal:
                base_s = None if step_s is None else step_s[nom_pos : nom_pos + 1]
                base_act = self._call_base_policy(cur_z[nom_pos : nom_pos + 1], state=base_s)
                act = act.clone()
                act[nom_pos] = base_act.squeeze(0)
            actions_list.append(act)
            cur_z = self.world_model.step_canonical_latent(cur_z, act)

        actions = torch.stack(actions_list, dim=1)
        stats = self.world_model.rollout_return_stats(
            s.unsqueeze(0).expand(num_batch, -1), actions, descs, gamma=self.config.gamma
        )
        raw_spread = self._select_raw_spread(stats.value_spread, stats.state_delta_spread)
        q_np = stats.mean_return.detach().cpu().numpy().astype(np.float64)
        u_cal = self.calibrator.scale(w, q_np, raw_spread)
        return q_np, u_cal

    @torch.no_grad()
    def _evaluate_niche_pair(
        self, state: Tensor, active_niche: int
    ) -> tuple[float, float, float, float]:
        """Evaluate only [nominal_niche, active_niche] with exact parity to _evaluate_niches."""
        if (
            "_evaluate_niches" in self.__dict__
            or type(self)._evaluate_niches is not DualProcessAgent._evaluate_niches
        ):
            q_np, u_cal = self._evaluate_niches(state)
            return (
                float(q_np[self.nominal_niche]),
                float(q_np[active_niche]),
                float(u_cal[self.nominal_niche]),
                float(u_cal[active_niche]),
            )

        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype)
        all_descs = self._archive_descs_for(wm_device, wm_dtype)
        pair_descs = torch.stack([all_descs[self.nominal_niche], all_descs[active_niche]], dim=0)
        q_np, u_cal = self._evaluate_niche_batch(
            s, pair_descs, 0, dynamic_descs=True, graph_tag="pair2", allow_prune=False
        )
        return float(q_np[0]), float(q_np[1]), float(u_cal[0]), float(u_cal[1])

    @torch.no_grad()
    def _evaluate_niches(
        self, state: Tensor
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate all archive niches over w steps in a single rollout pass."""
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype)
        descs = self._archive_descs_for(wm_device, wm_dtype)
        return self._evaluate_niche_batch(
            s, descs, self.nominal_niche, dynamic_descs=False, graph_tag="all", allow_prune=True
        )

    @staticmethod
    def _unpack_ucb_selection(
        sel: tuple[Any, ...],
    ) -> tuple[int, float, float, float, float, float | None]:
        if len(sel) == 6:
            return int(sel[0]), float(sel[1]), float(sel[2]), float(sel[3]), float(sel[4]), float(sel[5])
        return int(sel[0]), float(sel[1]), float(sel[2]), float(sel[3]), float(sel[1]), None

    @torch.no_grad()
    def _select_niche_ucb_with_scores(
        self,
        state: Tensor,
        tau_oos: float | None = None,
        exclude_niche: int | None = None,
        *,
        update_counts: bool = False,
        feasible_mask: NDArray[np.bool_] | None = None,
    ) -> tuple[int, float, float, float, float, float]:
        """Single-pass UCB selection returning (best_idx, min_u_cal, best_ucb, cur_ucb, best_u_cal, cur_u_cal)."""
        q_np, u_cal = self._evaluate_niches(state)
        best_idx, min_u_cal, best_ucb, cur_ucb, _ = self.tier2_selector.select_backup(
            q_np,
            u_cal,
            step=self._step,
            active_niche=self._active_niche,
            tau_oos=tau_oos,
            exclude_niche=exclude_niche,
            update_counts=update_counts,
            feasible_mask=feasible_mask,
        )
        return best_idx, min_u_cal, best_ucb, cur_ucb, float(u_cal[best_idx]), float(u_cal[self._active_niche])

    @torch.no_grad()
    def select_niche_ucb(
        self,
        state: Tensor,
        tau_oos: float | None = None,
        exclude_niche: int | None = None,
    ) -> tuple[int, float]:
        """Score all archive descriptors via w-step closed-loop rollouts of LatentActor."""
        best_idx, min_u_cal = self._select_niche_ucb_with_scores(
            state, tau_oos=tau_oos, exclude_niche=exclude_niche, update_counts=True
        )[:2]
        return best_idx, min_u_cal

    @torch.no_grad()
    def plan_mppi(
        self,
        state: Tensor,
        descriptor: Tensor,
        adapt_residual: bool | None = None,
        use_base_warmstart: bool | None = None,
    ) -> tuple[Tensor, bool]:
        """Run uncertainty-penalized MPPI warm-started from System 1 with optional residual adaptation."""
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype)
        desc = _align_flat_tensor(descriptor, self.world_model.desc_dim, "descriptor", wm_device, wm_dtype)
        use_adapter = self._use_residual_adapter if adapt_residual is None else bool(adapt_residual)
        base_mod = self._nominal_policy_module()
        if use_base_warmstart is None:
            nom_desc = self._archive_descs_for(wm_device, wm_dtype)[self.nominal_niche]
            use_base = bool(
                self.use_base_on_nominal
                and base_mod is not None
                and torch.allclose(desc, nom_desc, atol=1e-6)
            )
        else:
            use_base = bool(use_base_warmstart and self.use_base_on_nominal and base_mod is not None)

        apply_res = bool(
            use_adapter and self.residual_adapter.is_ready and self.residual_adapter.fit()
        )
        init_mean_fresh = _rollout_warmstart_policy_fast(
            self.world_model,
            s,
            self.config.mppi_horizon,
            base_policy=base_mod,
            actor=self.actor,
            descriptor=desc,
            use_base=use_base,
            action_scale=self.actor.action_scale,
            residual_adapter=self.residual_adapter,
            apply_res=apply_res,
            call_base_fn=self._call_base_policy,
            call_actor_fn=self._call_actor,
        )
        init_mean = init_mean_fresh.clone()
        if (
            self._prev_mppi_mean is not None
            and self._prev_mppi_mean.ndim == 2
            and self._prev_mppi_mean.shape[0] > 2
            and self._prev_mppi_mean.shape[1] == init_mean.shape[1]
            and self.config.mppi_receding_blend > 0.0
            and self.config.mppi_horizon > 1
        ):
            b = float(self.config.mppi_receding_blend)
            prev = (
                self._prev_mppi_mean
                if (self._prev_mppi_mean.device == init_mean.device and self._prev_mppi_mean.dtype == init_mean.dtype)
                else self._prev_mppi_mean.to(device=init_mean.device, dtype=init_mean.dtype)
            )
            avail = prev[2:]
            pad_len = (self.config.mppi_horizon - 1) - int(avail.shape[0])
            shifted_prev = torch.cat([avail, init_mean_fresh[-pad_len:]], dim=0)
            init_mean[1:] = (1.0 - b) * init_mean_fresh[1:] + b * shifted_prev
        eff_pw: float | None = None
        base_pw = float(self.config.mppi_action_prior_weight)
        if (
            self.config.mppi_prior_drift_decay > 0.0
            and apply_res
            and base_pw > 0.0
            and len(self.residual_adapter) >= self.config.residual_drift_min_steps
        ):
            delta_std = (
                self.world_model.state_delta_anchor.delta_std
                if self.world_model.state_delta_anchor is not None
                else None
            )
            norm_drift = self.residual_adapter.normalized_drift(delta_std=delta_std)
            eff_pw = base_pw / (
                1.0 + self.config.mppi_prior_drift_decay * (max(norm_drift - 0.5, 0.0) ** 2)
            )
        action, adapted, mean_plan = run_mppi_plan_with_mean(
            world_model=self.world_model,
            state=s,
            descriptor=desc,
            config=self.config,
            residual_adapter=self.residual_adapter,
            adapt_residual=use_adapter,
            beta_uncertainty=self.config.mppi_beta_uncertainty,
            action_scale=self.actor.action_scale,
            init_mean=init_mean,
            action_prior=init_mean_fresh,
            action_prior_weight=eff_pw,
            constraint_upper=self._active_constraint_t,
            tensor_descriptor_fn=self.tensor_descriptor_fn,
        )
        self._prev_mppi_mean = mean_plan.detach()
        return action, adapted

    def _fill_s2_queue(self) -> None:
        self._s2_queue.clear()
        stride = self.config.s2_replan_stride
        if stride > 1 and self._prev_mppi_mean is not None:
            limit = min(stride, int(self._prev_mppi_mean.shape[0]))
            for idx in range(1, limit):
                self._s2_queue.append(self._prev_mppi_mean[idx].clone())

    def _pop_s2_queue(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        action = self._s2_queue.popleft()
        if action.device != device or action.dtype != dtype:
            action = action.to(device=device, dtype=dtype)
        if self._prev_mppi_mean is not None and self._prev_mppi_mean.shape[0] > 1:
            self._prev_mppi_mean = self._prev_mppi_mean[1:]
        return action

    def _run_s2_plan(
        self, s: Tensor, warm_niche: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[Tensor, bool]:
        self._last_s2_warm_niche = warm_niche
        desc = self._archive_descs_for(device, dtype)[warm_niche]
        action, adapted = self.plan_mppi(
            s,
            desc,
            use_base_warmstart=(warm_niche == self.nominal_niche),
        )
        self._last_s2_adapted = adapted
        self._fill_s2_queue()
        return action, adapted

    def _clear_s2_state(self) -> None:
        self._prev_mppi_mean = None
        self._s2_queue.clear()
        self._last_s2_adapted = False
        self._last_alert_td = None
        self._last_alert_thresh = None

    def _commit_niche_switch(
        self,
        target_niche: int,
        s: Tensor,
        *,
        td_res: float | None,
        thresh: float | None,
        u_cal_val: float | None,
        t0: float,
    ) -> tuple[Tensor, StepInfo]:
        self.tier2_selector.commit_switch(target_niche)
        self._active_niche = target_niche
        self._switched_from_nominal = (self._active_niche != self.nominal_niche)
        self.shift_detector.clear_on_switch()
        self._clear_s2_state()
        action = self._system1_action(s, self._active_niche)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return action, StepInfo("niche_switch", self._active_niche, td_res, thresh, u_cal_val, False, elapsed_ms)

    @torch.no_grad()
    def act(self, state: Tensor) -> tuple[Tensor, StepInfo]:
        """Select action via fast System 1, zero-search UCB niche switch, or RA-MPPI."""
        t0 = time.perf_counter()
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype, require_finite=True)
        self._step += 1
        device, dtype = wm_device, wm_dtype
        w = self.config.online_window

        # Suite A: immediate conformal descriptor feasibility check (+ post-onset online violation guard).
        if (
            self._active_constraint_np is not None
            and self._steps_since_check >= w
            and (self._step - self._constraint_set_step) >= w
            and self._check_online_constraint_violation(s)
        ):
            self._ep_infeasible_niches.add(self._active_niche)
        feasible_mask = self._conformal_feasible_mask()
        if feasible_mask is not None and not bool(feasible_mask[self._active_niche]):
            tau_oos = self.config.tau_oos_multiplier * self.calibrator.u_max(w)
            if self._allow_niche_switch and bool(np.any(feasible_mask)):
                best_f_idx, min_u_f, _, _, _, _ = self._unpack_ucb_selection(
                    self._select_niche_ucb_with_scores(
                        s, tau_oos=tau_oos, feasible_mask=feasible_mask
                    )
                )
                return self._commit_niche_switch(
                    best_f_idx, s, td_res=None, thresh=None, u_cal_val=min_u_f, t0=t0
                )
            if self._allow_system2:
                self._in_alert = True
                if self._s2_queue:
                    action = self._pop_s2_queue(device, dtype)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return action, StepInfo(
                        "system2_ra_mppi", self._active_niche, None, None, None, self._last_s2_adapted, elapsed_ms
                    )
                action, adapted = self._run_s2_plan(s, self._active_niche, device, dtype)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return action, StepInfo("system2_ra_mppi", self._active_niche, None, None, None, adapted, elapsed_ms)

        on_nominal = self._active_niche == self.nominal_niche
        fast_surprise = self.shift_detector.is_fast_surprise(self._step, on_nominal)
        should_check = (len(self._window) >= w and self._steps_since_check >= w) or (
            fast_surprise and len(self._window) >= w
        )
        is_window_boundary = self._steps_since_check >= w
        details = self._compute_td_residual_details(s) if should_check else None
        if details is not None and is_window_boundary:
            self._steps_since_check = 0

        if details is None and fast_surprise:
            table = self.calibrator.get_table(w)
            dyn_med = _table_cal_dyn_median(table)
            self.residual_adapter.flush_stale_nominal(
                dyn_med, min_keep=min(len(self._window), max(self._fast_surprise_streak, 2))
            )
            self._fast_surprise_streak = 0
            if (
                self._allow_niche_switch
                and not self._switched_from_nominal
                and self.archive_descriptors.shape[0] > 1
                and (feasible_mask is None or bool(np.any(feasible_mask)))
            ):
                tau_oos = self.config.tau_oos_multiplier * self.calibrator.u_max(w)
                sel_fs_kw: dict[str, Any] = {"tau_oos": tau_oos, "exclude_niche": self._active_niche}
                if feasible_mask is not None:
                    sel_fs_kw["feasible_mask"] = feasible_mask
                best_alt_idx, min_u_cal, best_alt_ucb, current_ucb, best_u_cal, current_u_cal = (
                    self._unpack_ucb_selection(self._select_niche_ucb_with_scores(s, **sel_fs_kw))
                )
                if not self._allow_system2 or self.tier2_selector.should_switch(
                    best_alt_idx=best_alt_idx,
                    active_niche=self._active_niche,
                    nominal_niche=self.nominal_niche,
                    min_u_cal=min_u_cal,
                    best_u_cal=best_u_cal,
                    tau_oos=tau_oos,
                    best_alt_ucb=best_alt_ucb,
                    current_ucb=current_ucb,
                    current_u_cal=current_u_cal,
                ):
                    return self._commit_niche_switch(
                        best_alt_idx, s, td_res=None, thresh=None, u_cal_val=min_u_cal, t0=t0
                    )

            if not self._allow_system2:
                action = self._system1_action(s, self._active_niche)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return action, StepInfo("system1", self._active_niche, None, None, None, False, elapsed_ms)

            self._in_alert = True
            self._last_alert_td = None
            self._last_alert_thresh = None
            warm_niche = self.nominal_niche if self._switched_from_nominal else self._active_niche
            action, adapted = self._run_s2_plan(s, warm_niche, device, dtype)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system2_ra_mppi", self._active_niche, None, None, None, adapted, elapsed_ms)

        if details is None:
            if self._in_alert and self._allow_system2:
                if self._s2_queue:
                    action = self._pop_s2_queue(device, dtype)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return action, StepInfo(
                        "system2_ra_mppi",
                        self._active_niche,
                        self._last_alert_td,
                        self._last_alert_thresh,
                        None,
                        self._last_s2_adapted,
                        elapsed_ms,
                    )
                action, adapted = self._run_s2_plan(s, self._last_s2_warm_niche, device, dtype)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return action, StepInfo(
                    "system2_ra_mppi",
                    self._active_niche,
                    self._last_alert_td,
                    self._last_alert_thresh,
                    None,
                    adapted,
                    elapsed_ms,
                )
            self._prev_mppi_mean = None
            action = self._system1_action(s, self._active_niche)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system1", self._active_niche, None, None, None, False, elapsed_ms)

        td_res, thresh, pred_ret, raw_td_res, raw_spread_scalar, mean_dyn_rmse = details
        table = self.calibrator.get_table(w)
        stratum_dyn_thr = table.dyn_rmse_threshold_for_pred(pred_ret)
        stratum_dyn_errs = table.dyn_errs_for_pred(pred_ret)
        stratum_dyn_q50 = _table_dyn_median(table, pred_ret, stratum_dyn_errs)
        stratum_dyn_q80 = (
            _table_dyn_q80(table, pred_ret, stratum_dyn_errs)
            if (on_nominal and stratum_dyn_q50 is not None and mean_dyn_rmse is not None)
            else None
        )
        if is_window_boundary:
            if self.config.detector_mode == "conformal_dyn":
                p_val = (
                    self.calibrator.conformal_dyn_p_value(w, pred_ret, mean_dyn_rmse)
                    if (mean_dyn_rmse is not None and on_nominal)
                    else None
                )
            else:
                use_dyn_for_cusum = (
                    self.config.detector_mode == "combined"
                    and (mean_dyn_rmse is not None)
                    and on_nominal
                    and (table.cal_scores is None or self._step > 2 * w)
                )
                cusum_dyn_rmse = mean_dyn_rmse if use_dyn_for_cusum else None
                p_val = self.calibrator.conformal_p_value(
                    w, pred_ret, raw_td_res, raw_spread_scalar, dyn_rmse=cusum_dyn_rmse
                )
            self.shift_detector.update_cusum(p_val)

        was_in_alert = self._in_alert
        confirmed_violation, single_violation, cusum_alert, severe_dyn_violation = (
            self.shift_detector.evaluate_window_alarm(
                on_nominal=on_nominal,
                td_res=td_res,
                thresh=thresh,
                mean_dyn_rmse=mean_dyn_rmse,
                stratum_dyn_thr=stratum_dyn_thr,
                stratum_dyn_q50=stratum_dyn_q50,
                stratum_dyn_q80=stratum_dyn_q80,
                step_dyn_thr=table.step_dyn_rmse_threshold,
                fast_surprise=fast_surprise,
            )
        )
        if was_in_alert and not confirmed_violation:
            self._clear_s2_state()

        if not confirmed_violation:
            if (not single_violation) and (not cusum_alert):
                if on_nominal:
                    self.shift_detector.tier3_stabilize_used = False
                    self.shift_detector.tier3_steps_remaining = 0
                    self.shift_detector.tier2_reject_cooldown = 0
                nominal_physics_restored = (
                    stratum_dyn_q50 is None
                    or mean_dyn_rmse is None
                    or mean_dyn_rmse <= stratum_dyn_q50
                )
                tau_oos = self.config.tau_oos_multiplier * self.calibrator.u_max(w)
                nominal_feasible = feasible_mask is None or bool(feasible_mask[self.nominal_niche])
                if (
                    nominal_feasible
                    and (self._active_niche != self.nominal_niche or self._switched_from_nominal)
                    and nominal_physics_restored
                ):
                    self._post_switch_clean_windows += 1
                    if self._post_switch_clean_windows >= self.config.rollback_clean_windows:
                        self._switched_from_nominal = False
                        if self._active_niche != self.nominal_niche and self._allow_niche_switch:
                            q_nom, q_act, u_nom, u_act = self._evaluate_niche_pair(s, self._active_niche)
                            if self.tier2_selector.nominal_beats_active_pair(
                                q_nom,
                                q_act,
                                u_nom,
                                u_act,
                                step=self._step,
                                nominal_niche=self.nominal_niche,
                                active_niche=self._active_niche,
                                tau_oos=tau_oos,
                            ):
                                return self._commit_niche_switch(
                                    self.nominal_niche,
                                    s,
                                    td_res=td_res,
                                    thresh=thresh,
                                    u_cal_val=u_nom,
                                    t0=t0,
                                )
                probe_allowed = nominal_feasible and (
                    (not self.config.probe_require_nominal_dyn_clean) or nominal_physics_restored
                )
                if (
                    probe_allowed
                    and self.config.probe_nominal_every_windows > 0
                    and self._active_niche != self.nominal_niche
                    and self._allow_niche_switch
                ):
                    self.shift_detector.adapted_clean_windows += 1
                    if self.shift_detector.adapted_clean_windows >= self.config.probe_nominal_every_windows:
                        self.shift_detector.adapted_clean_windows = 0
                        q_nom, q_act, u_nom, u_act = self._evaluate_niche_pair(s, self._active_niche)
                        if self.tier2_selector.nominal_beats_active_pair(
                            q_nom,
                            q_act,
                            u_nom,
                            u_act,
                            step=self._step,
                            nominal_niche=self.nominal_niche,
                            active_niche=self._active_niche,
                            tau_oos=tau_oos,
                            margin=self.config.probe_nominal_margin,
                        ):
                            return self._commit_niche_switch(
                                self.nominal_niche,
                                s,
                                td_res=td_res,
                                thresh=thresh,
                                u_cal_val=u_nom,
                                t0=t0,
                            )
            self._clear_s2_state()
            action = self._system1_action(s, self._active_niche)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system1", self._active_niche, td_res, thresh, None, False, elapsed_ms)

        dyn_med = float(stratum_dyn_q50) if stratum_dyn_q50 is not None else 0.0

        start_tier3_first = (
            self._allow_system2
            and self.config.tier3_first_steps > 0
            and on_nominal
            and not self._switched_from_nominal
            and not was_in_alert
            and not fast_surprise
            and not severe_dyn_violation
            and not self.shift_detector.tier3_stabilize_used
        )
        continue_tier3_first = (
            self._allow_system2
            and self.config.tier3_first_steps > 0
            and self.shift_detector.tier3_steps_remaining > 0
            and on_nominal
            and not self._switched_from_nominal
            and not severe_dyn_violation
        )
        use_tier3_first = start_tier3_first or continue_tier3_first
        skip_tier2_cooldown = (
            self._allow_system2
            and self.config.tier2_reject_cooldown_windows > 0
            and self.shift_detector.tier2_reject_cooldown > 0
        )
        if skip_tier2_cooldown:
            self.shift_detector.tier2_reject_cooldown -= 1

        if use_tier3_first or skip_tier2_cooldown or not self._allow_niche_switch or (
            self._allow_system2
            and self._switched_from_nominal
            and self._post_switch_clean_windows < self.config.rollback_clean_windows
        ):
            if not self._allow_system2:
                action = self._system1_action(s, self._active_niche)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return action, StepInfo("system1", self._active_niche, td_res, thresh, None, False, elapsed_ms)
            if start_tier3_first:
                self.shift_detector.tier3_stabilize_used = True
                self.shift_detector.tier3_steps_remaining = max(self.config.tier3_first_steps - w, 0)
            elif continue_tier3_first:
                self.shift_detector.tier3_steps_remaining = max(self.shift_detector.tier3_steps_remaining - w, 0)
            if not self._in_alert:
                self.residual_adapter.flush_stale_nominal(dyn_med, min_keep=min(len(self._window), w))
            self._fast_surprise_streak = 0
            self._in_alert = True
            self._last_alert_td = td_res
            self._last_alert_thresh = thresh
            if self.config.tier2_defer_mppi_on_reject and self._s2_queue:
                action = self._pop_s2_queue(device, dtype)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return action, StepInfo(
                    "system2_ra_mppi", self._active_niche, td_res, thresh, None, self._last_s2_adapted, elapsed_ms
                )
            warm_niche = self._active_niche
            if self._switched_from_nominal and self._active_niche != self.nominal_niche:
                q_nom, q_act, u_nom, u_act = self._evaluate_niche_pair(s, self._active_niche)
                nom_s, act_s = self.tier2_selector.score_pair(
                    q_nom,
                    q_act,
                    u_nom,
                    u_act,
                    step=self._step,
                    nominal_niche=self.nominal_niche,
                    active_niche=self._active_niche,
                )
                if nom_s >= act_s:
                    warm_niche = self.nominal_niche
            action, adapted = self._run_s2_plan(s, warm_niche, device, dtype)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system2_ra_mppi", self._active_niche, td_res, thresh, None, adapted, elapsed_ms)

        if not self._in_alert:
            self.residual_adapter.flush_stale_nominal(dyn_med, min_keep=min(len(self._window), w))

        tau_oos = self.config.tau_oos_multiplier * self.calibrator.u_max(w)
        exclude_niche = self._active_niche if self.archive_descriptors.shape[0] > 1 else None
        if feasible_mask is not None and not bool(np.any(feasible_mask)):
            best_alt_idx, min_u_cal, best_alt_ucb, current_ucb, best_u_cal, current_u_cal = (
                self._active_niche,
                math.inf,
                -math.inf,
                0.0,
                math.inf,
                math.inf,
            )
        else:
            sel_kw: dict[str, Any] = {"tau_oos": tau_oos, "exclude_niche": exclude_niche}
            if feasible_mask is not None:
                sel_kw["feasible_mask"] = feasible_mask
            best_alt_idx, min_u_cal, best_alt_ucb, current_ucb, best_u_cal, current_u_cal = (
                self._unpack_ucb_selection(self._select_niche_ucb_with_scores(s, **sel_kw))
            )

        if not self._allow_system2 or (
            self.archive_descriptors.shape[0] > 1
            and self.tier2_selector.should_switch(
                best_alt_idx=best_alt_idx,
                active_niche=self._active_niche,
                nominal_niche=self.nominal_niche,
                min_u_cal=min_u_cal,
                best_u_cal=best_u_cal,
                tau_oos=tau_oos,
                best_alt_ucb=best_alt_ucb,
                current_ucb=current_ucb,
                current_u_cal=current_u_cal,
            )
        ):
            self.shift_detector.tier2_reject_cooldown = 0
            return self._commit_niche_switch(
                best_alt_idx, s, td_res=td_res, thresh=thresh, u_cal_val=min_u_cal, t0=t0
            )

        if self.config.tier2_reject_cooldown_windows > 0:
            self.shift_detector.tier2_reject_cooldown = self.config.tier2_reject_cooldown_windows
        self._fast_surprise_streak = 0
        self._in_alert = True
        self._last_alert_td = td_res
        self._last_alert_thresh = thresh
        warm_niche = best_alt_idx if (min_u_cal <= tau_oos and best_alt_ucb > current_ucb) else self._active_niche
        self._last_s2_warm_niche = warm_niche
        if self.config.tier2_defer_mppi_on_reject:
            if self._s2_queue:
                action = self._pop_s2_queue(device, dtype)
                mode_out = "system2_ra_mppi"
                adapted_out = self._last_s2_adapted
            else:
                action = self._system1_action(s, self._active_niche)
                mode_out = "system1"
                adapted_out = False
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo(mode_out, self._active_niche, td_res, thresh, min_u_cal, adapted_out, elapsed_ms)

        action, adapted = self._run_s2_plan(s, warm_niche, device, dtype)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return action, StepInfo("system2_ra_mppi", self._active_niche, td_res, thresh, min_u_cal, adapted, elapsed_ms)
