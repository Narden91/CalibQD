"""Matched control baselines sharing the DualProcessAgent evaluation interface."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import ArrayLike, NDArray
from torch import Tensor

from calibqd._runtime import (
    _align_flat_tensor,
    _can_use_cuda_graph,
    _capture_cuda_graph,
    _module_device_dtype,
    _module_graph_version,
    _validate_flat_finite_no_transfer,
    _world_model_device_dtype,
)
from calibqd.adapters import (
    OnlineSGDDynamicsAdapter,
    ResidualDynamicsAdapter,
    _observe_dyn_step_fast,
)
from calibqd.agent import DualProcessAgent, StepInfo
from calibqd.config import AgentConfig
from calibqd.conformal import MondrianEnsembleCalibrator
from calibqd.detector import _select_ucb_index_with_scores
from calibqd.mppi import _rollout_warmstart_policy_fast, run_mppi_plan_with_mean
from calibqd.policy import BehaviorConditionedPolicy, LatentActor
from calibqd.world_model import ValueEnsemble

if TYPE_CHECKING:
    from calibqd.qd import PolicySpec

__all__ = [
    "ActionProjectedPolicyAgent",
    "AlwaysOnMPCBaseline",
    "DirectTakeoverBaseline",
    "MatchedMultiPolicyRouterBaseline",
    "MultiPolicyRouterBaseline",
    "OnlineSGDDynamicsAdapter",
    "RvSPolicyAgent",
    "SingleElitePolicyAgent",
    "UnadaptedOOSMPPIBaseline",
]


def _as_1d_descriptor(descriptor: ArrayLike | Tensor, expected_dim: int) -> Tensor:
    tensor = torch.as_tensor(descriptor, dtype=torch.float32).detach()
    if tensor.ndim == 2 and tensor.shape[0] == 1:
        tensor = tensor.squeeze(0)
    if tensor.ndim != 1 or tensor.shape[0] != expected_dim:
        raise ValueError(
            f"descriptor must have shape [{expected_dim}] (or [1, {expected_dim}]); "
            f"got {tuple(tensor.shape)}."
        )
    if not torch.all(torch.isfinite(tensor)):
        raise ValueError("descriptor must contain only finite values.")
    return tensor


def _validate_elite_bank(
    world_model: ValueEnsemble,
    elite_solutions: ArrayLike | Tensor,
    elite_descriptors: ArrayLike | Tensor,
    policy_spec: PolicySpec,
    uncertainty_source: str,
) -> tuple[Tensor, Tensor]:
    solutions = torch.as_tensor(elite_solutions, dtype=torch.float32).detach()
    descriptors = torch.as_tensor(elite_descriptors, dtype=torch.float32).detach()
    if solutions.ndim != 2 or solutions.shape[0] == 0:
        raise ValueError("elite_solutions must have shape [num_elites, param_dim].")
    if solutions.shape[1] != policy_spec.param_dim:
        raise ValueError(
            f"elite_solutions width {solutions.shape[1]} != policy_spec.param_dim={policy_spec.param_dim}."
        )
    if not torch.all(torch.isfinite(solutions)):
        raise ValueError("elite_solutions must contain only finite values.")
    if descriptors.ndim != 2 or descriptors.shape[0] != solutions.shape[0]:
        raise ValueError("elite_descriptors must have shape [num_elites, desc_dim] matching elite_solutions.")
    if descriptors.shape[1] != world_model.desc_dim:
        raise ValueError(
            f"elite_descriptors width {descriptors.shape[1]} != world_model.desc_dim={world_model.desc_dim}."
        )
    if not torch.all(torch.isfinite(descriptors)):
        raise ValueError("elite_descriptors must contain only finite values.")
    if policy_spec.latent_dim != world_model.config.latent_dim:
        raise ValueError(
            f"policy_spec.latent_dim ({policy_spec.latent_dim}) != world_model.config.latent_dim ({world_model.config.latent_dim})."
        )
    if policy_spec.action_dim != world_model.action_dim:
        raise ValueError(
            f"policy_spec.action_dim ({policy_spec.action_dim}) != world_model.action_dim ({world_model.action_dim})."
        )
    if uncertainty_source not in {"value", "state_delta", "max", "rms"}:
        raise ValueError("uncertainty_source must be 'value', 'state_delta', 'max', or 'rms'.")
    if uncertainty_source in {"state_delta", "max", "rms"} and world_model.state_delta_anchor is None:
        raise ValueError(
            f"uncertainty_source={uncertainty_source!r} requires world_model.state_delta_anchor to be enabled."
        )
    return solutions, descriptors


class AlwaysOnMPCBaseline:
    """Runs MPPI continuously (unpenalized if beta_uncertainty=0, spread-penalized if >0)."""

    def __init__(
        self,
        world_model: ValueEnsemble,
        descriptor: ArrayLike | Tensor,
        config: AgentConfig | None = None,
        beta_uncertainty: float | None = None,
        adapt_residual: bool = False,
        action_scale: float = 1.0,
        base_policy: nn.Module | None = None,
        warmstart_from_base: bool = True,
        receding_horizon: bool = True,
        mppi_samples: int | None = None,
        mppi_iterations: int | None = None,
        mppi_horizon: int | None = None,
        mppi_noise_sigma: float | None = None,
        mppi_action_prior_weight: float | None = None,
        receding_blend: float | None = None,
        replan_stride: int | None = None,
        tensor_descriptor_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    ) -> None:
        self.world_model = world_model
        self.descriptor = _as_1d_descriptor(descriptor, world_model.desc_dim)
        self.config = config or AgentConfig()
        beta = (
            self.config.mppi_beta_uncertainty
            if beta_uncertainty is None
            else float(beta_uncertainty)
        )
        if not math.isfinite(beta) or beta < 0.0:
            raise ValueError(f"beta_uncertainty must be finite and non-negative; got {beta}.")
        self.beta_uncertainty = beta
        self.adapt_residual = bool(adapt_residual)
        self.action_scale = float(action_scale)
        if not math.isfinite(self.action_scale) or self.action_scale <= 0.0:
            raise ValueError(f"action_scale must be finite and positive; got {action_scale}.")
        self.base_policy = base_policy
        self.warmstart_from_base = bool(warmstart_from_base)
        self.receding_horizon = bool(receding_horizon)
        if mppi_samples is not None:
            mppi_samples_int = int(mppi_samples)
            if mppi_samples_int < 1:
                raise ValueError(f"mppi_samples must be >= 1; got {mppi_samples}.")
            self.mppi_samples: int | None = mppi_samples_int
        else:
            self.mppi_samples = None
        if mppi_iterations is not None:
            mppi_iterations_int = int(mppi_iterations)
            if mppi_iterations_int < 1:
                raise ValueError(f"mppi_iterations must be >= 1; got {mppi_iterations}.")
            self.mppi_iterations: int | None = mppi_iterations_int
        else:
            self.mppi_iterations = None
        if mppi_horizon is not None:
            mppi_horizon_int = int(mppi_horizon)
            if mppi_horizon_int < 1:
                raise ValueError(f"mppi_horizon must be >= 1; got {mppi_horizon}.")
            self.mppi_horizon: int | None = mppi_horizon_int
        else:
            self.mppi_horizon = None
        if mppi_noise_sigma is not None:
            noise_sigma_f = float(mppi_noise_sigma)
            if not math.isfinite(noise_sigma_f) or noise_sigma_f <= 0.0:
                raise ValueError(f"mppi_noise_sigma must be finite and positive; got {mppi_noise_sigma}.")
            self.mppi_noise_sigma: float | None = noise_sigma_f
        else:
            self.mppi_noise_sigma = None
        if mppi_action_prior_weight is not None:
            prior_w_f = float(mppi_action_prior_weight)
            if not math.isfinite(prior_w_f) or prior_w_f < 0.0:
                raise ValueError(
                    f"mppi_action_prior_weight must be finite and non-negative; got {mppi_action_prior_weight}."
                )
            self.mppi_action_prior_weight: float | None = prior_w_f
        else:
            self.mppi_action_prior_weight = None
        if receding_blend is not None:
            blend_f = float(receding_blend)
            if not math.isfinite(blend_f) or not (0.0 <= blend_f <= 1.0):
                raise ValueError(f"receding_blend must lie in [0, 1]; got {receding_blend}.")
            self.receding_blend: float | None = blend_f
        else:
            self.receding_blend = None
        if replan_stride is not None:
            stride_int = int(replan_stride)
            if isinstance(replan_stride, bool) or stride_int < 1:
                raise ValueError(f"replan_stride must be an integer >= 1; got {replan_stride}.")
            self.replan_stride = stride_int
        else:
            self.replan_stride = 1

        delta_std = (
            world_model.state_delta_anchor.delta_std
            if world_model.state_delta_anchor is not None
            else None
        )
        self.residual_adapter: ResidualDynamicsAdapter | None = (
            ResidualDynamicsAdapter(
                state_dim=world_model.state_dim,
                action_dim=world_model.action_dim,
                buffer_size=self.config.residual_buffer_size,
                min_steps=self.config.residual_min_steps,
                ridge_lambda=self.config.ridge_lambda,
                delta_std=delta_std,
            )
            if self.adapt_residual
            else None
        )
        self._active_niche = 0
        self._step = 0
        self._prev_mean: Tensor | None = None
        self._action_queue: deque[Tensor] = deque()
        self._last_adapted: bool = False
        eff_h = self.config.mppi_horizon if self.mppi_horizon is None else self.mppi_horizon
        eff_n = self.config.mppi_samples if self.mppi_samples is None else self.mppi_samples
        eff_it = self.config.mppi_iterations if self.mppi_iterations is None else self.mppi_iterations
        self._effective_config: AgentConfig = (
            self.config
            if (self.mppi_horizon is None and self.mppi_samples is None and self.mppi_iterations is None)
            else replace(
                self.config,
                mppi_horizon=eff_h,
                mppi_samples=eff_n,
                mppi_iterations=eff_it,
            )
        )
        self._desc_wm_cache: Tensor | None = None
        self.tensor_descriptor_fn = tensor_descriptor_fn
        self._active_constraint_t: Tensor | None = None

    def set_constraint(self, constraint_upper: ArrayLike | Tensor | None) -> None:
        """Set or clear active descriptor upper caps c_max for Constrained SP-MPPI."""
        if constraint_upper is None:
            self._active_constraint_t = None
            return
        arr = (
            constraint_upper.detach().cpu().numpy().astype(np.float64).reshape(-1)
            if isinstance(constraint_upper, Tensor)
            else np.asarray(constraint_upper, dtype=np.float64).reshape(-1)
        )
        if arr.size != self.world_model.desc_dim or np.any(np.isnan(arr)):
            raise ValueError(f"constraint_upper must have {self.world_model.desc_dim} non-NaN entries.")
        self._active_constraint_t = (
            torch.as_tensor(arr, dtype=torch.float32) if bool(np.any(np.isfinite(arr))) else None
        )

    def _descriptor_for(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        if (
            self._desc_wm_cache is None
            or self._desc_wm_cache.device != device
            or self._desc_wm_cache.dtype != dtype
        ):
            self._desc_wm_cache = self.descriptor.to(device=device, dtype=dtype)
        return self._desc_wm_cache

    def reset_episode(self, initial_niche: int = 0) -> None:
        if self.residual_adapter is not None:
            self.residual_adapter.reset()
        self._active_niche = int(initial_niche)
        self._step = 0
        self._prev_mean = None
        self._action_queue.clear()
        self._last_adapted = False
        self._active_constraint_t = None

    def observe_transition(
        self,
        state: Tensor,
        action: Tensor,
        reward: float,
        next_state: Tensor,
    ) -> None:
        reward_f = float(reward)
        if not math.isfinite(reward_f):
            raise ValueError(f"reward must be finite; got {reward}.")
        if self.residual_adapter is None:
            _validate_flat_finite_no_transfer(state, self.world_model.state_dim, "state")
            _validate_flat_finite_no_transfer(action, self.world_model.action_dim, "action")
            _validate_flat_finite_no_transfer(next_state, self.world_model.state_dim, "next_state")
            return
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype, require_finite=True)
        a = _align_flat_tensor(action, self.world_model.action_dim, "action", wm_device, wm_dtype, require_finite=True)
        ns = _align_flat_tensor(
            next_state, self.world_model.state_dim, "next_state", wm_device, wm_dtype, require_finite=True
        )
        anchor = self.world_model.state_delta_anchor
        residual, nom_delta, _, finite_ok = _observe_dyn_step_fast(self.world_model, s, a, ns)
        if not finite_ok:
            raise ValueError("Non-finite residual or nominal delta encountered in observe_transition.")
        self.residual_adapter.add(
            s,
            a,
            residual,
            nom_delta=nom_delta if anchor is not None else None,
            raw_reward=reward_f,
            world_model=self.world_model,
            _skip_finite_check=True,
        )

    def _call_base_policy(self, z: Tensor, state: Tensor | None = None) -> Tensor:
        assert self.base_policy is not None
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        bp_dev, bp_dt = _module_device_dtype(self.base_policy)
        use_raw = state is not None and getattr(self.base_policy, "uses_raw_state", False)
        with torch.no_grad():
            if bp_dev is not None and bp_dt is not None:
                z_in = z if (z.device == bp_dev and z.dtype == bp_dt) else z.to(device=bp_dev, dtype=bp_dt)
                if use_raw:
                    assert state is not None
                    s_in = state if (state.device == bp_dev and state.dtype == bp_dt) else state.to(device=bp_dev, dtype=bp_dt)
                    act = self.base_policy(z_in, state=s_in)
                else:
                    act = self.base_policy(z_in)
            else:
                act = self.base_policy(z, state=state) if use_raw else self.base_policy(z)
        act = torch.clamp(act, -self.action_scale, self.action_scale)
        return act if (act.device == wm_device and act.dtype == wm_dtype) else act.to(device=wm_device, dtype=wm_dtype)

    def _rollout_base_policy(
        self, s: Tensor, horizon: int, wm_device: torch.device, wm_dtype: torch.dtype
    ) -> Tensor | None:
        del wm_device, wm_dtype
        if self.base_policy is None or not self.warmstart_from_base:
            return None
        apply_res = bool(
            self.adapt_residual
            and self.residual_adapter is not None
            and self.residual_adapter.is_ready
            and self.residual_adapter.fit()
        )
        return _rollout_warmstart_policy_fast(
            self.world_model,
            s,
            horizon,
            base_policy=self.base_policy,
            actor=None,
            descriptor=None,
            use_base=True,
            action_scale=self.action_scale,
            residual_adapter=self.residual_adapter,
            apply_res=apply_res,
            call_base_fn=self._call_base_policy,
        )

    @torch.no_grad()
    def act(self, state: Tensor) -> tuple[Tensor, StepInfo]:
        t0 = time.perf_counter()
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype, require_finite=True)
        self._step += 1
        if self._action_queue:
            queued = self._action_queue.popleft()
            if queued.device != wm_device or queued.dtype != wm_dtype:
                queued = queued.to(device=wm_device, dtype=wm_dtype)
            if self._prev_mean is not None and self._prev_mean.shape[0] > 1:
                shifted = self._prev_mean[1:]
                shifted._calibqd_finite = True  # type: ignore[attr-defined]
                self._prev_mean = shifted
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            mode = "system2_ra_mppi" if self._last_adapted else "system2_mpc"
            return queued, StepInfo(mode, self._active_niche, None, None, None, self._last_adapted, elapsed_ms)
        effective_cfg = self._effective_config
        horizon = effective_cfg.mppi_horizon
        act_dim = self.world_model.action_dim
        a_bc_rollout = self._rollout_base_policy(s, horizon, wm_device, wm_dtype)
        init_mean: Tensor | None
        prev_finite = (
            self._prev_mean is not None
            and self._prev_mean.ndim == 2
            and self._prev_mean.shape[0] > 2
            and self._prev_mean.shape[1] == act_dim
            and (
                bool(getattr(self._prev_mean, "_calibqd_finite", False))
                or bool(torch.all(torch.isfinite(self._prev_mean)))
            )
        )
        if self.receding_horizon and prev_finite:
            assert self._prev_mean is not None
            prev_t = (
                self._prev_mean
                if (self._prev_mean.device == wm_device and self._prev_mean.dtype == wm_dtype)
                else self._prev_mean.to(device=wm_device, dtype=wm_dtype)
            )
            if horizon > 1 and a_bc_rollout is not None:
                blend = (
                    self.config.mppi_receding_blend
                    if self.receding_blend is None
                    else self.receding_blend
                )
                avail = prev_t[2 : min(prev_t.shape[0], horizon + 1)]
                pad_len = (horizon - 1) - int(avail.shape[0])
                shifted_prev = (
                    torch.cat([avail, a_bc_rollout[-pad_len:]], dim=0) if pad_len > 0 else avail[: horizon - 1]
                )
                init_mean = a_bc_rollout.clone()
                init_mean[1:] = (1.0 - blend) * a_bc_rollout[1:] + blend * shifted_prev
            elif a_bc_rollout is not None:
                init_mean = a_bc_rollout.clone()
            else:
                init_mean = torch.zeros((horizon, act_dim), device=wm_device, dtype=wm_dtype)
                if horizon > 1:
                    avail_len = min(horizon - 1, int(prev_t.shape[0]) - 1)
                    init_mean[:avail_len] = prev_t[1 : 1 + avail_len]
        else:
            init_mean = a_bc_rollout

        base_pw = (
            self.config.mppi_action_prior_weight
            if self.mppi_action_prior_weight is None
            else self.mppi_action_prior_weight
        )
        effective_pw: float | None = base_pw
        if (
            self.adapt_residual
            and self.residual_adapter is not None
            and self.residual_adapter.is_ready
            and base_pw > 0.0
        ):
            delta_std = (
                self.world_model.state_delta_anchor.delta_std
                if self.world_model.state_delta_anchor is not None
                else None
            )
            norm_drift = self.residual_adapter.normalized_drift(delta_std=delta_std)
            effective_pw = float(base_pw) / (
                1.0 + 4.0 * (max(norm_drift - 0.5, 0.0) ** 2)
            )

        action, adapted, mean_plan = run_mppi_plan_with_mean(
            world_model=self.world_model,
            state=s,
            descriptor=self._descriptor_for(wm_device, wm_dtype),
            config=effective_cfg,
            residual_adapter=self.residual_adapter,
            adapt_residual=self.adapt_residual,
            beta_uncertainty=self.beta_uncertainty,
            action_scale=self.action_scale,
            init_mean=init_mean,
            action_prior=a_bc_rollout,
            action_prior_weight=effective_pw,
            noise_sigma=self.mppi_noise_sigma,
            constraint_upper=self._active_constraint_t,
            tensor_descriptor_fn=self.tensor_descriptor_fn,
        )
        prev_det = mean_plan.detach()
        prev_det._calibqd_finite = True  # type: ignore[attr-defined]
        self._prev_mean = prev_det
        self._action_queue.clear()
        for step_idx in range(1, min(self.replan_stride, int(prev_det.shape[0]))):
            self._action_queue.append(prev_det[step_idx])
        self._last_adapted = bool(adapted)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        mode = "system2_ra_mppi" if adapted else "system2_mpc"
        return action, StepInfo(mode, self._active_niche, None, None, None, adapted, elapsed_ms)


class DirectTakeoverBaseline(DualProcessAgent):
    """Calibrating-WAMs-style [C83] ablation: skips UCB niche switching and goes S1 -> S2."""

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
        archive_desc_uncertainty: Tensor | None = None,
        tensor_descriptor_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    ) -> None:
        patched = replace(config or AgentConfig(), allow_niche_switch=False)
        super().__init__(
            actor=actor,
            world_model=world_model,
            calibrator=calibrator,
            archive_descriptors=archive_descriptors,
            config=patched,
            uncertainty_source=uncertainty_source,
            nominal_niche=nominal_niche,
            use_base_on_nominal=use_base_on_nominal,
            nominal_policy=nominal_policy,
            archive_desc_uncertainty=archive_desc_uncertainty,
            tensor_descriptor_fn=tensor_descriptor_fn,
        )


class UnadaptedOOSMPPIBaseline(DualProcessAgent):
    """Dual-process ablation running unadapted OOS MPPI without residual fitting."""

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
    ) -> None:
        patched = replace(config or AgentConfig(), use_residual_adapter=False)
        super().__init__(
            actor=actor,
            world_model=world_model,
            calibrator=calibrator,
            archive_descriptors=archive_descriptors,
            config=patched,
            uncertainty_source=uncertainty_source,
            nominal_niche=nominal_niche,
            use_base_on_nominal=use_base_on_nominal,
            nominal_policy=nominal_policy,
        )


class SingleElitePolicyAgent:
    """Fast (< 1 ms) evaluator for a single archive elite policy parameter vector theta."""

    def __init__(
        self,
        world_model: ValueEnsemble,
        policy_param: ArrayLike | Tensor,
        policy_spec: PolicySpec,
        niche_index: int = 0,
        base_policy: nn.Module | None = None,
    ) -> None:
        from calibqd.qd import single_policy_action

        param_tensor = torch.as_tensor(policy_param, dtype=torch.float32).detach().reshape(-1)
        if param_tensor.numel() != policy_spec.param_dim:
            raise ValueError(
                f"policy_param length {param_tensor.numel()} does not match "
                f"policy_spec.param_dim={policy_spec.param_dim}."
            )
        if not torch.all(torch.isfinite(param_tensor)):
            raise ValueError("policy_param must contain only finite values.")
        if policy_spec.latent_dim != world_model.config.latent_dim:
            raise ValueError(
                f"policy_spec.latent_dim ({policy_spec.latent_dim}) != world_model.config.latent_dim ({world_model.config.latent_dim})."
            )
        if policy_spec.action_dim != world_model.action_dim:
            raise ValueError(
                f"policy_spec.action_dim ({policy_spec.action_dim}) != world_model.action_dim ({world_model.action_dim})."
            )
        self.world_model = world_model
        self.policy_param = param_tensor
        self.policy_spec = policy_spec
        self.niche_index = int(niche_index)
        self.base_policy = base_policy
        self._active_niche = self.niche_index
        self._single_policy_action = single_policy_action
        self._cached_param: Tensor | None = None
        self._is_zero_param: bool = bool(torch.all(param_tensor == 0))
        self._base_uses_raw: bool = bool(
            base_policy is not None and getattr(base_policy, "uses_raw_state", False)
        )
        self._s1_graph: tuple[object, ...] | None = None

    def reset_episode(self, initial_niche: int | None = None) -> None:
        self._active_niche = self.niche_index if initial_niche is None else int(initial_niche)

    def observe_transition(
        self,
        state: Tensor,
        action: Tensor,
        reward: float,
        next_state: Tensor,
    ) -> None:
        del state, action, reward, next_state

    def _param_for(self, latent: Tensor) -> Tensor:
        if (
            self._cached_param is None
            or self._cached_param.device != latent.device
            or self._cached_param.dtype != latent.dtype
        ):
            self._cached_param = self.policy_param.to(device=latent.device, dtype=latent.dtype)
        return self._cached_param

    @torch.no_grad()
    def act(self, state: Tensor) -> tuple[Tensor, StepInfo]:
        t0 = time.perf_counter()
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype, require_finite=True)
        scale = self.policy_spec.action_scale

        if self._is_zero_param and self._base_uses_raw and self.base_policy is not None:
            bp = self.base_policy
            if _can_use_cuda_graph(wm_device, wm_dtype, bp):
                key = ("zero_raw", _module_graph_version(bp), wm_device, wm_dtype)
                if self._s1_graph is None or self._s1_graph[0] != key:
                    buf_s = torch.zeros((1, self.world_model.state_dim), device=wm_device, dtype=wm_dtype)
                    buf_act = torch.zeros((self.policy_spec.action_dim,), device=wm_device, dtype=wm_dtype)

                    def _body() -> None:
                        buf_act.copy_(torch.clamp(bp(buf_s, state=buf_s), -scale, scale).reshape(-1))

                    graph = _capture_cuda_graph(wm_device, _body)
                    self._s1_graph = (key, graph, buf_s, buf_act)
                _, graph, buf_s, buf_act = self._s1_graph
                buf_s[0].copy_(s)
                graph.replay()  # type: ignore[union-attr]
                action = buf_act.clone()  # type: ignore[union-attr]
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return action, StepInfo("system1", self._active_niche, None, None, None, False, elapsed_ms)

            s_in = s.unsqueeze(0)
            bp_dev, bp_dt = _module_device_dtype(bp)
            s_bp = s_in if (bp_dev is None or (s_in.device == bp_dev and s_in.dtype == bp_dt)) else s_in.to(device=bp_dev, dtype=bp_dt)
            action = torch.clamp(bp(s_bp, state=s_bp), -scale, scale).to(device=wm_device, dtype=wm_dtype).reshape(self.policy_spec.action_dim)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system1", self._active_niche, None, None, None, False, elapsed_ms)

        if _can_use_cuda_graph(wm_device, wm_dtype, self.world_model, self.base_policy):
            key = (
                "elite",
                _module_graph_version(self.world_model),
                _module_graph_version(self.base_policy),
                wm_device,
                wm_dtype,
            )
            if self._s1_graph is None or self._s1_graph[0] != key:
                buf_s = torch.zeros((1, self.world_model.state_dim), device=wm_device, dtype=wm_dtype)
                buf_act = torch.zeros((self.policy_spec.action_dim,), device=wm_device, dtype=wm_dtype)
                param_gpu = self.policy_param.to(device=wm_device, dtype=wm_dtype)

                def _body() -> None:
                    z_g = self.world_model.encode(buf_s, detach=True)
                    act_g = self._single_policy_action(
                        param_gpu, z_g, self.policy_spec, base_policy=self.base_policy, state=buf_s
                    )
                    buf_act.copy_(act_g.reshape(self.policy_spec.action_dim))

                graph = _capture_cuda_graph(wm_device, _body)
                self._s1_graph = (key, graph, buf_s, buf_act, param_gpu)
            _, graph, buf_s, buf_act, _keep_param = self._s1_graph
            buf_s[0].copy_(s)
            graph.replay()  # type: ignore[union-attr]
            action = buf_act.clone()  # type: ignore[union-attr]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system1", self._active_niche, None, None, None, False, elapsed_ms)

        s_in = s.unsqueeze(0)
        z = self.world_model.encode(s_in, detach=True)
        action = self._single_policy_action(
            self._param_for(z), z, self.policy_spec, base_policy=self.base_policy, state=s_in
        )
        action = action.reshape(self.policy_spec.action_dim)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return action, StepInfo("system1", self._active_niche, None, None, None, False, elapsed_ms)


class ActionProjectedPolicyAgent:
    """Hard runtime action-projection baseline over IQL/BC (Suite A anti-triviality check)."""

    def __init__(
        self,
        world_model: ValueEnsemble,
        policy: nn.Module,
        task: str,
        action_scale: float = 1.0,
    ) -> None:
        self.world_model = world_model
        self.policy = policy
        self.task = task.strip().lower()
        self.action_scale = float(action_scale)
        self._active_constraint: NDArray[np.float64] | None = None

    def reset_episode(self, initial_niche: int | None = None) -> None:
        del initial_niche
        self._active_constraint = None

    def set_constraint(self, constraint_upper: ArrayLike | Tensor | None) -> None:
        if constraint_upper is None:
            self._active_constraint = None
            return
        arr = (
            constraint_upper.detach().cpu().numpy().astype(np.float64).reshape(-1)
            if isinstance(constraint_upper, Tensor)
            else np.asarray(constraint_upper, dtype=np.float64).reshape(-1)
        )
        self._active_constraint = arr if bool(np.any(np.isfinite(arr))) else None

    def observe_transition(self, state: Tensor, action: Tensor, reward: float, next_state: Tensor) -> None:
        del state, action, reward, next_state

    @torch.no_grad()
    def act(self, state: Tensor) -> tuple[Tensor, StepInfo]:
        t0 = time.perf_counter()
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype, require_finite=True)
        bp_dev, bp_dt = _module_device_dtype(self.policy)
        use_raw = bool(getattr(self.policy, "uses_raw_state", False))
        s_in = s.unsqueeze(0)
        if use_raw:
            s_bp = s_in if (bp_dev is None or (s_in.device == bp_dev and s_in.dtype == bp_dt)) else s_in.to(device=bp_dev, dtype=bp_dt)
            act = self.policy(s_bp, state=s_bp)
        else:
            z_in = self.world_model.encode(s_in, detach=True)
            z_bp = z_in if (bp_dev is None or (z_in.device == bp_dev and z_in.dtype == bp_dt)) else z_in.to(device=bp_dev, dtype=bp_dt)
            act = self.policy(z_bp)
        a = torch.clamp(act.to(device=wm_device, dtype=wm_dtype).reshape(-1), -self.action_scale, self.action_scale)

        c = self._active_constraint
        if c is not None:
            from calibqd.datasets import descriptor_to_physical

            if self.task in {"walker2d", "hopper", "halfcheetah", "pen"} and c.size >= 2 and math.isfinite(float(c[1])):
                c_rms = max(descriptor_to_physical(self.task, 1, float(min(max(c[1], 0.0), 1.0))), 0.0)
                rms = float(torch.sqrt(torch.mean(a * a) + 1e-12).item())
                if rms > c_rms and rms > 1e-8:
                    a = a * (c_rms / rms)
            elif self.task == "ant" and a.numel() >= 8:
                a = a.clone()
                # Dim 0: true +x front share (0:4 vs 4:8); Dim 1: true +y left share (2:6 vs 0,1,6,7).
                # Iterate alternating projections so simultaneous front+left caps converge cleanly on overlap (2:4).
                has_fb = c.size >= 1 and math.isfinite(float(c[0]))
                has_lr = c.size >= 2 and math.isfinite(float(c[1]))
                c_fb = min(max(descriptor_to_physical("ant", 0, float(min(max(c[0], 0.0), 1.0))), 1e-3), 1.0 - 1e-3) if has_fb else 1.0
                c_lr = min(max(descriptor_to_physical("ant", 1, float(min(max(c[1], 0.0), 1.0))), 1e-3), 1.0 - 1e-3) if has_lr else 1.0
                n_passes = 8 if (has_fb and has_lr) else 1
                for _ in range(n_passes):
                    changed = False
                    if has_fb:
                        r_f = float(torch.sqrt(torch.mean(a[0:4] ** 2) + 1e-12).item())
                        r_b = float(torch.sqrt(torch.mean(a[4:8] ** 2) + 1e-12).item())
                        r_f_max = (c_fb / (1.0 - c_fb)) * r_b
                        if r_f > r_f_max + 1e-7 and r_f > 1e-8:
                            a[0:4] = a[0:4] * (r_f_max / r_f)
                            changed = True
                    if has_lr:
                        r_l = float(torch.sqrt(torch.mean(a[2:6] ** 2) + 1e-12).item())
                        r_r = float(torch.sqrt(torch.mean(torch.cat([a[0:2], a[6:8]]) ** 2) + 1e-12).item())
                        r_l_max = (c_lr / (1.0 - c_lr)) * r_r
                        if r_l > r_l_max + 1e-7 and r_l > 1e-8:
                            a[2:6] = a[2:6] * (r_l_max / r_l)
                            changed = True
                    if not changed:
                        break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return a, StepInfo("system1", 0, None, None, None, False, elapsed_ms)


class RvSPolicyAgent:
    """Behavior-Conditioned IQL (RvS) baseline targeting min(d_nom, c_max) with zero QD archive."""

    def __init__(
        self,
        world_model: ValueEnsemble,
        policy: BehaviorConditionedPolicy,
        nominal_descriptor: ArrayLike | Tensor,
    ) -> None:
        self.world_model = world_model
        self.policy = policy
        self.nominal_descriptor = _as_1d_descriptor(nominal_descriptor, world_model.desc_dim)
        self._target_desc: Tensor = self.nominal_descriptor.clone()

    def reset_episode(self, initial_niche: int | None = None) -> None:
        del initial_niche
        self._target_desc = self.nominal_descriptor.clone()

    def set_constraint(self, constraint_upper: ArrayLike | Tensor | None) -> None:
        if constraint_upper is None:
            self._target_desc = self.nominal_descriptor.clone()
            return
        arr = (
            constraint_upper.detach().cpu().numpy().astype(np.float64).reshape(-1)
            if isinstance(constraint_upper, Tensor)
            else np.asarray(constraint_upper, dtype=np.float64).reshape(-1)
        )
        nom_np = self.nominal_descriptor.detach().cpu().numpy().astype(np.float64)
        target_np = np.where(np.isfinite(arr), np.minimum(nom_np, arr), nom_np)
        self._target_desc = torch.as_tensor(target_np, dtype=torch.float32)

    def observe_transition(self, state: Tensor, action: Tensor, reward: float, next_state: Tensor) -> None:
        del state, action, reward, next_state

    @torch.no_grad()
    def act(self, state: Tensor) -> tuple[Tensor, StepInfo]:
        t0 = time.perf_counter()
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype, require_finite=True)
        p_dev, p_dt = _module_device_dtype(self.policy)
        dev = wm_device if p_dev is None else p_dev
        dt = wm_dtype if p_dt is None else p_dt
        a = self.policy(s.unsqueeze(0).to(device=dev, dtype=dt), self._target_desc.unsqueeze(0).to(device=dev, dtype=dt))
        action = a.to(device=wm_device, dtype=wm_dtype).reshape(-1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return action, StepInfo("system1", 0, None, None, None, False, elapsed_ms)


class _EliteBankActor(nn.Module):
    """Explicit elite parameter bank exposing the LatentActor interface."""

    def __init__(
        self,
        elite_solutions: Tensor,
        elite_descriptors: Tensor,
        policy_spec: PolicySpec,
        base_policy: nn.Module | None = None,
    ) -> None:
        from calibqd.qd import batched_policy_actions, single_policy_action

        super().__init__()
        self.register_buffer("elites", elite_solutions.detach().clone())
        self.register_buffer("elite_descs", elite_descriptors.detach().clone())
        self.policy_spec = policy_spec
        self.base_policy = base_policy
        self.latent_dim = int(policy_spec.latent_dim)
        self.action_dim = int(policy_spec.action_dim)
        self.desc_dim = int(elite_descriptors.shape[1])
        self.action_scale = float(policy_spec.action_scale)
        self._batched_policy_actions = batched_policy_actions
        self._single_policy_action = single_policy_action

    def forward(self, latent: Tensor, descriptor: Tensor, state: Tensor | None = None) -> Tensor:
        elites = self.elites
        if elites.device != latent.device or elites.dtype != latent.dtype:
            elites = elites.to(device=latent.device, dtype=latent.dtype)
        if latent.shape[0] == elites.shape[0] and descriptor.shape[0] == elites.shape[0]:
            return self._batched_policy_actions(
                elites,
                latent,
                self.policy_spec,
                base_policy=self.base_policy,
                states=state,
            )
        descs = self.elite_descs
        if descs.device != descriptor.device or descs.dtype != descriptor.dtype:
            descs = descs.to(device=descriptor.device, dtype=descriptor.dtype)
        if latent.shape[0] == 1:
            dists = ((descs - descriptor) ** 2).sum(dim=-1)
            idx = dists.argmin().view(1)
            param = elites.index_select(0, idx).squeeze(0)
            return self._single_policy_action(
                param,
                latent,
                self.policy_spec,
                base_policy=self.base_policy,
                state=state,
            )
        dists = ((descriptor.unsqueeze(1) - descs.unsqueeze(0)) ** 2).sum(dim=-1)
        idx = dists.argmin(dim=-1)
        params = elites.index_select(0, idx)
        return self._batched_policy_actions(
            params,
            latent,
            self.policy_spec,
            base_policy=self.base_policy,
            states=state,
        )


class MatchedMultiPolicyRouterBaseline(DualProcessAgent):
    """Single-factor distillation ablation: identical to DualProcessAgent except explicit elites replace LatentActor."""

    def __init__(
        self,
        world_model: ValueEnsemble,
        elite_solutions: ArrayLike | Tensor,
        elite_descriptors: ArrayLike | Tensor,
        policy_spec: PolicySpec,
        calibrator: MondrianEnsembleCalibrator,
        config: AgentConfig | None = None,
        uncertainty_source: str = "value",
        nominal_niche: int = 0,
        use_base_on_nominal: bool = True,
        base_policy: nn.Module | None = None,
        nominal_policy: nn.Module | None = None,
        adapted_niche_value_weight: float = 0.0,
        residual_adapter: ResidualDynamicsAdapter | None = None,
        archive_desc_uncertainty: ArrayLike | Tensor | None = None,
        tensor_descriptor_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    ) -> None:
        solutions, descriptors = _validate_elite_bank(
            world_model, elite_solutions, elite_descriptors, policy_spec, uncertainty_source
        )
        wm_device, wm_dtype = _world_model_device_dtype(world_model)
        elite_actor = _EliteBankActor(
            solutions.to(device=wm_device, dtype=wm_dtype),
            descriptors.to(device=wm_device, dtype=wm_dtype),
            policy_spec,
            base_policy=base_policy,
        )
        elite_actor.training = False
        super().__init__(
            actor=elite_actor,  # type: ignore[arg-type]
            world_model=world_model,
            calibrator=calibrator,
            archive_descriptors=descriptors,
            config=config,
            uncertainty_source=uncertainty_source,
            nominal_niche=nominal_niche,
            use_base_on_nominal=use_base_on_nominal,
            nominal_policy=nominal_policy,
            adapted_niche_value_weight=adapted_niche_value_weight,
            residual_adapter=residual_adapter,
            archive_desc_uncertainty=archive_desc_uncertainty,
            tensor_descriptor_fn=tensor_descriptor_fn,
        )
        self._elite_actor = elite_actor
        self.policy_spec = policy_spec
        self.base_policy = base_policy

    def _system1_action(self, state: Tensor, niche_idx: int) -> Tensor:
        if niche_idx == self.nominal_niche and self.use_base_on_nominal and self._nominal_policy_module() is not None:
            return super()._system1_action(state, niche_idx)
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s_in = state.unsqueeze(0)
        z = self.world_model.encode(s_in, detach=True)
        elites = self._elite_actor.elites
        if elites.device != wm_device or elites.dtype != wm_dtype:
            elites = elites.to(device=wm_device, dtype=wm_dtype)
        return self._elite_actor._single_policy_action(
            elites[niche_idx],
            z,
            self.policy_spec,
            base_policy=self.base_policy,
            state=s_in,
        ).squeeze(0)


class MultiPolicyRouterBaseline:
    """EvoDRL-style [C49] explicit UCB router over K archive elite parameter vectors."""

    def __init__(
        self,
        world_model: ValueEnsemble,
        elite_solutions: ArrayLike | Tensor,
        elite_descriptors: ArrayLike | Tensor,
        policy_spec: PolicySpec,
        calibrator: MondrianEnsembleCalibrator | None = None,
        config: AgentConfig | None = None,
        uncertainty_source: str = "value",
        allow_system2: bool = False,
        base_policy: nn.Module | None = None,
        nominal_policy: nn.Module | None = None,
    ) -> None:
        solutions, descriptors = _validate_elite_bank(
            world_model, elite_solutions, elite_descriptors, policy_spec, uncertainty_source
        )
        self.world_model = world_model
        self.elite_solutions = solutions
        self.elite_descriptors = descriptors
        self.policy_spec = policy_spec
        self.calibrator = calibrator
        self.config = config or AgentConfig()
        self.uncertainty_source = uncertainty_source
        self.allow_system2 = bool(allow_system2)
        self.base_policy = base_policy
        self.nominal_policy = nominal_policy
        self.nominal_niche = 0

        self._delegate: MatchedMultiPolicyRouterBaseline | None = None
        if calibrator is not None:
            self._delegate = MatchedMultiPolicyRouterBaseline(
                world_model=world_model,
                elite_solutions=solutions,
                elite_descriptors=descriptors,
                policy_spec=policy_spec,
                calibrator=calibrator,
                config=self.config,
                uncertainty_source=uncertainty_source,
                nominal_niche=0,
                use_base_on_nominal=(nominal_policy is not None),
                base_policy=base_policy,
                nominal_policy=nominal_policy,
            )
            self._delegate._allow_system2 = self.allow_system2
            if not self.allow_system2:
                self._delegate._use_residual_adapter = False
            self._elite_actor = self._delegate._elite_actor
        else:
            wm_device, wm_dtype = _world_model_device_dtype(world_model)
            self._elite_actor = _EliteBankActor(
                solutions.to(device=wm_device, dtype=wm_dtype),
                descriptors.to(device=wm_device, dtype=wm_dtype),
                policy_spec,
                base_policy=base_policy,
            )
            self._elite_actor.training = False

        self._ucb_counts = np.zeros(solutions.shape[0], dtype=np.float64)
        self._active_niche = 0
        self._step = 0

    @property
    def residual_adapter(self) -> ResidualDynamicsAdapter | None:
        if self._delegate is not None and self.allow_system2:
            return self._delegate.residual_adapter
        return None

    def reset_episode(self, initial_niche: int = 0) -> None:
        if not 0 <= initial_niche < self.elite_solutions.shape[0]:
            raise ValueError(
                f"initial_niche {initial_niche} out of range [0, {self.elite_solutions.shape[0]})."
            )
        if self._delegate is not None:
            self._delegate.reset_episode(initial_niche)
        self._ucb_counts.fill(0.0)
        self._active_niche = int(initial_niche)
        self._step = 0

    def observe_transition(
        self,
        state: Tensor,
        action: Tensor,
        reward: float,
        next_state: Tensor,
    ) -> None:
        if self._delegate is not None:
            self._delegate.observe_transition(state, action, reward, next_state)
            return
        reward_f = float(reward)
        if not math.isfinite(reward_f):
            raise ValueError(f"reward must be finite; got {reward}.")
        _validate_flat_finite_no_transfer(state, self.world_model.state_dim, "state")
        _validate_flat_finite_no_transfer(action, self.world_model.action_dim, "action")
        _validate_flat_finite_no_transfer(next_state, self.world_model.state_dim, "next_state")

    @torch.no_grad()
    def compute_td_residual(self, current_state: Tensor) -> tuple[float, float] | None:
        if self._delegate is not None:
            return self._delegate.compute_td_residual(current_state)
        return None

    def _combine_raw_spread_uncalibrated(
        self, value_spread: NDArray[np.floating], dyn_spread: NDArray[np.floating] | None
    ) -> NDArray[np.float64]:
        val_np = np.asarray(value_spread, dtype=np.float64)
        if self.uncertainty_source == "value":
            return val_np
        if dyn_spread is None:
            raise ValueError(
                f"state_delta_spread is required when uncertainty_source={self.uncertainty_source!r}; got None."
            )
        dyn_np = np.asarray(dyn_spread, dtype=np.float64)
        if self.uncertainty_source == "state_delta":
            return dyn_np
        if self.uncertainty_source == "rms":
            return np.hypot(val_np, dyn_np)
        return np.maximum(val_np, dyn_np)

    def _call_nominal_row(self, z_row: Tensor, s_row: Tensor | None, device: torch.device, dtype: torch.dtype) -> Tensor:
        assert self.nominal_policy is not None
        act_scale = self.policy_spec.action_scale
        np_dev, np_dt = _module_device_dtype(self.nominal_policy)
        use_raw = bool(getattr(self.nominal_policy, "uses_raw_state", False)) and s_row is not None
        if use_raw:
            assert s_row is not None
            s_in = s_row if (np_dev is None or (s_row.device == np_dev and s_row.dtype == np_dt)) else s_row.to(device=np_dev, dtype=np_dt)
            out = torch.clamp(self.nominal_policy(s_in, state=s_in), -act_scale, act_scale)
        else:
            z_in = z_row if (np_dev is None or (z_row.device == np_dev and z_row.dtype == np_dt)) else z_row.to(device=np_dev, dtype=np_dt)
            out = torch.clamp(self.nominal_policy(z_in), -act_scale, act_scale)
        return out if (out.device == device and out.dtype == dtype) else out.to(device=device, dtype=dtype)

    @torch.no_grad()
    def _evaluate_elites(self, state: Tensor) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self._delegate is not None:
            return self._delegate._evaluate_niches(state)

        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype)
        w = self.config.online_window
        num_elites = self.elite_solutions.shape[0]
        descs = self.elite_descriptors.to(device=wm_device, dtype=wm_dtype)
        anchor = self.world_model.state_delta_anchor
        gamma_f = float(self.config.gamma)

        if anchor is not None:
            k = self.world_model.config.ensemble_size
            cur_s_k = s.view(1, 1, -1).expand(k, num_elites, -1)
            desc_k = descs.unsqueeze(0).expand(k, -1, -1)
            obs_std = anchor.obs_std.to(device=wm_device, dtype=wm_dtype)
            spread_w = anchor.spread_weights.to(device=wm_device, dtype=wm_dtype)
            head_returns: Tensor | None = None
            spreads: list[Tensor] = []
            factor = 1.0
            for step_idx in range(w):
                cur_z_k = self.world_model.encode(cur_s_k, detach=True)
                cur_s_mean = cur_s_k.mean(dim=0)
                cur_z_mean = cur_z_k.mean(dim=0)
                act = self._elite_actor(cur_z_mean, descs, state=cur_s_mean)
                if self.nominal_policy is not None:
                    nom_act = self._call_nominal_row(cur_z_mean[0:1], cur_s_mean[0:1], wm_device, wm_dtype)
                    act = act.clone()
                    act[0] = nom_act.squeeze(0)
                act_k = act.unsqueeze(0).expand(k, -1, -1)
                step_r = self.world_model.predict_rewards_k(cur_z_k, act_k)
                head_returns = step_r if step_idx == 0 else (head_returns + factor * step_r)  # type: ignore[operator]
                cur_s_k = cur_s_k + anchor.predict_deltas_per_head(cur_s_k, act_k)
                spreads.append(((cur_s_k / obs_std).std(dim=0, unbiased=False) * spread_w).sum(dim=-1))
                factor *= gamma_f
            assert head_returns is not None
            final_z_k = self.world_model.encode(cur_s_k, detach=True)
            head_returns = head_returns + factor * self.world_model.predict_values_k(final_z_k, desc_k)
            packed = torch.stack(
                [head_returns.mean(dim=0), head_returns.std(dim=0, unbiased=False), torch.stack(spreads, dim=0).mean(dim=0)],
                dim=0,
            ).cpu().numpy()
            q_np = packed[0].astype(np.float64)
            u_raw = self._combine_raw_spread_uncalibrated(packed[1], packed[2])
            return q_np, u_raw

        cur_z = self.world_model.encode(s.unsqueeze(0), detach=True).expand(num_elites, -1)
        s_step0 = s.unsqueeze(0).expand(num_elites, -1)
        actions_list: list[Tensor] = []
        for step_idx in range(w):
            step_s = s_step0 if step_idx == 0 else None
            act = self._elite_actor(cur_z, descs, state=step_s)
            if self.nominal_policy is not None:
                nom_s = None if step_s is None else step_s[0:1]
                nom_act = self._call_nominal_row(cur_z[0:1], nom_s, wm_device, wm_dtype)
                act = act.clone()
                act[0] = nom_act.squeeze(0)
            actions_list.append(act)
            cur_z = self.world_model.step_canonical_latent(cur_z, act)
        stats = self.world_model.rollout_return_stats(
            s.unsqueeze(0).expand(num_elites, -1), torch.stack(actions_list, dim=1), descs, gamma=gamma_f
        )
        q_np = stats.mean_return.detach().cpu().numpy().astype(np.float64)
        dyn_np = None if stats.state_delta_spread is None else stats.state_delta_spread.detach().cpu().numpy()
        u_raw = self._combine_raw_spread_uncalibrated(stats.value_spread.detach().cpu().numpy(), dyn_np)
        return q_np, u_raw

    @torch.no_grad()
    def select_elite_ucb(
        self,
        state: Tensor,
        tau_oos: float | None = None,
        exclude_niche: int | None = None,
    ) -> tuple[int, float]:
        if self._delegate is not None:
            return self._delegate.select_niche_ucb(state, tau_oos=tau_oos, exclude_niche=exclude_niche)
        q_np, u_score = self._evaluate_elites(state)
        best_idx, min_u, _ = _select_ucb_index_with_scores(
            q_np,
            u_score,
            self._ucb_counts,
            step=self._step,
            config=self.config,
            tau_oos=tau_oos,
            exclude_niche=exclude_niche,
            update_counts=True,
        )
        return best_idx, min_u

    def _elite_action(self, state: Tensor, elite_idx: int) -> Tensor:
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype)
        s_in = s.unsqueeze(0)
        if elite_idx == 0 and self.nominal_policy is not None:
            if getattr(self.nominal_policy, "uses_raw_state", False):
                return self._call_nominal_row(s_in, s_in, wm_device, wm_dtype).squeeze(0)
            z = self.world_model.encode(s_in, detach=True)
            return self._call_nominal_row(z, s_in, wm_device, wm_dtype).squeeze(0)
        z = self.world_model.encode(s_in, detach=True)
        elites = self._elite_actor.elites
        if elites.device != wm_device or elites.dtype != wm_dtype:
            elites = elites.to(device=wm_device, dtype=wm_dtype)
        return self._elite_actor._single_policy_action(
            elites[elite_idx],
            z,
            self.policy_spec,
            base_policy=self.base_policy,
            state=s_in,
        ).squeeze(0)

    @torch.no_grad()
    def act(self, state: Tensor) -> tuple[Tensor, StepInfo]:
        if self._delegate is not None:
            action, info = self._delegate.act(state)
            self._active_niche = self._delegate._active_niche
            self._step = self._delegate._step
            return action, info

        t0 = time.perf_counter()
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype, require_finite=True)
        self._step += 1
        w = self.config.online_window
        if (self._step - 1) % w == 0:
            best_idx, min_u = self.select_elite_ucb(s)
            switched = best_idx != self._active_niche
            self._active_niche = best_idx
            action = self._elite_action(s, self._active_niche)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            mode = "niche_switch" if switched else "system1"
            return action, StepInfo(mode, self._active_niche, None, None, min_u, False, elapsed_ms)
        action = self._elite_action(s, self._active_niche)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return action, StepInfo("system1", self._active_niche, None, None, None, False, elapsed_ms)
