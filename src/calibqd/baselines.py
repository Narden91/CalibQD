"""Matched control baselines sharing the DualProcessAgent evaluation interface."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import ArrayLike, NDArray
from torch import Tensor

from calibqd.agent import (
    DualProcessAgent,
    ResidualDynamicsAdapter,
    StepInfo,
    _align_flat_tensor,
    _can_use_cuda_graph,
    _capture_cuda_graph,
    _compute_ucb_scores_vector,
    _compute_window_td_details,
    _module_device_dtype,
    _module_graph_version,
    _observe_dyn_step_fast,
    _rollout_warmstart_policy_fast,
    _select_ucb_index_with_scores,
    _table_cal_dyn_median,
    _validate_flat_finite_no_transfer,
    _world_model_device_dtype,
    run_mppi_plan_with_mean,
)
from calibqd.config import AgentConfig
from calibqd.conformal import MondrianEnsembleCalibrator
from calibqd.policy import LatentActor
from calibqd.world_model import ValueEnsemble

if TYPE_CHECKING:
    from calibqd.qd import PolicySpec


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
            and self._prev_mean.shape == (horizon, act_dim)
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
                shifted_prev = torch.cat([prev_t[2:], a_bc_rollout[-1:]], dim=0)
                init_mean = a_bc_rollout.clone()
                init_mean[1:] = (1.0 - blend) * a_bc_rollout[1:] + blend * shifted_prev
            elif a_bc_rollout is not None:
                init_mean = a_bc_rollout.clone()
            else:
                init_mean = torch.zeros((horizon, act_dim), device=wm_device, dtype=wm_dtype)
                if horizon > 1:
                    init_mean[:-1] = prev_t[1:]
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
        )


class UnadaptedOOSMPPIBaseline(DualProcessAgent):
    """Dual-process ablation running unadapted OOS MPPI without ridge residual fitting."""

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
        from calibqd.qd import batched_policy_actions, single_policy_action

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
        self._batched_policy_actions = batched_policy_actions
        self._single_policy_action = single_policy_action

        self.nominal_niche = 0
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
            if self.allow_system2
            else None
        )
        self._window: deque[tuple[Tensor, Tensor, float]] = deque(maxlen=self.config.online_window)
        self._dyn_rmse_window: deque[float] = deque(maxlen=self.config.online_window)
        self._ucb_counts = np.zeros(solutions.shape[0], dtype=np.float64)
        self._active_niche = 0
        self._step = 0
        self._steps_since_check = 0
        self._violation_streak = 0
        self._in_alert = False
        self._switched_from_nominal = False
        self._post_switch_clean_windows = 0
        self._cusum_score = 0.0
        self._s2_action_queue: deque[Tensor] = deque()
        self._s2_last_adapted = False
        self._elites_wm_cache: Tensor | None = None
        self._descs_wm_cache: Tensor | None = None
        self._s1_nom_graph: tuple[object, ...] | None = None
        self._s1_elite_graph: tuple[object, ...] | None = None
        self._elite_eval_graphs: dict[object, object] = {}

    def _elites_for(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        if (
            self._elites_wm_cache is None
            or self._elites_wm_cache.device != device
            or self._elites_wm_cache.dtype != dtype
        ):
            self._elites_wm_cache = self.elite_solutions.to(device=device, dtype=dtype)
        return self._elites_wm_cache

    def _descs_for(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        if (
            self._descs_wm_cache is None
            or self._descs_wm_cache.device != device
            or self._descs_wm_cache.dtype != dtype
        ):
            self._descs_wm_cache = self.elite_descriptors.to(device=device, dtype=dtype)
        return self._descs_wm_cache

    def reset_episode(self, initial_niche: int = 0) -> None:
        if not 0 <= initial_niche < self.elite_solutions.shape[0]:
            raise ValueError(
                f"initial_niche {initial_niche} out of range [0, {self.elite_solutions.shape[0]})."
            )
        self._window.clear()
        self._dyn_rmse_window.clear()
        if self.residual_adapter is not None:
            self.residual_adapter.reset()
        self._ucb_counts.fill(0.0)
        self._active_niche = int(initial_niche)
        self._step = 0
        self._steps_since_check = 0
        self._violation_streak = 0
        self._in_alert = False
        self._switched_from_nominal = False
        self._post_switch_clean_windows = 0
        self._cusum_score = 0.0
        self._s2_action_queue.clear()
        self._s2_last_adapted = False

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
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype, require_finite=True)
        a = _align_flat_tensor(action, self.world_model.action_dim, "action", wm_device, wm_dtype, require_finite=True)
        ns = _align_flat_tensor(
            next_state, self.world_model.state_dim, "next_state", wm_device, wm_dtype, require_finite=True
        )
        self._window.append((s, a, reward_f))
        self._steps_since_check += 1
        anchor = self.world_model.state_delta_anchor
        if self.residual_adapter is not None or anchor is not None:
            residual, nom_delta, step_rmse, finite_ok = _observe_dyn_step_fast(self.world_model, s, a, ns)
            if not finite_ok:
                raise ValueError("Non-finite residual or nominal delta encountered in observe_transition.")
            if self.residual_adapter is not None:
                self.residual_adapter.add(
                    s,
                    a,
                    residual,
                    nom_delta=nom_delta if anchor is not None else None,
                    raw_reward=reward_f,
                    world_model=self.world_model,
                    _skip_finite_check=True,
                )
            if anchor is not None and step_rmse is not None:
                self._dyn_rmse_window.append(step_rmse)

    def _select_raw_spread(self, value_spread: Tensor, state_delta_spread: Tensor | None) -> np.ndarray:
        val_np = value_spread.detach().cpu().numpy()
        dyn_np = None if state_delta_spread is None else state_delta_spread.detach().cpu().numpy()
        if self.calibrator is not None:
            return self.calibrator.combine_spreads(
                self.config.online_window, val_np, dyn_np, self.uncertainty_source
            )
        if self.uncertainty_source == "value":
            return val_np
        if dyn_np is None:
            raise ValueError(
                f"state_delta_spread is required when uncertainty_source={self.uncertainty_source!r}; got None."
            )
        if self.uncertainty_source == "state_delta":
            return dyn_np
        if self.uncertainty_source == "rms":
            return np.hypot(val_np, dyn_np)
        return np.maximum(val_np, dyn_np)

    @torch.no_grad()
    def _compute_td_residual_details(
        self, current_state: Tensor
    ) -> tuple[float, float, float, float, float, float | None] | None:
        if self.calibrator is None:
            return None
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        cur_s = _align_flat_tensor(
            current_state, self.world_model.state_dim, "current_state", wm_device, wm_dtype
        )
        details = _compute_window_td_details(
            world_model=self.world_model,
            calibrator=self.calibrator,
            window=self._window,
            descriptor=self.elite_descriptors[self._active_niche],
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
        mean_dyn_rmse: float | None = None
        if self.world_model.state_delta_anchor is not None and len(self._dyn_rmse_window) == w:
            mean_dyn_rmse = sum(self._dyn_rmse_window) / len(self._dyn_rmse_window)
            if self._active_niche == self.nominal_niche:
                dyn_thr = table.dyn_rmse_threshold_for_pred(pred_return)
                if dyn_thr is not None and mean_dyn_rmse > dyn_thr:
                    td_residual = max(td_residual, threshold * (mean_dyn_rmse / dyn_thr))
        return td_residual, threshold, pred_return, raw_td_residual, raw_spread_scalar, mean_dyn_rmse

    @torch.no_grad()
    def compute_td_residual(self, current_state: Tensor) -> tuple[float, float] | None:
        details = self._compute_td_residual_details(current_state)
        if details is None:
            return None
        return details[0], details[1]

    @torch.no_grad()
    def _evaluate_elites(
        self, state: Tensor
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Score all K archive elite policies via parallel w-step physics-adapted rollouts."""
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype)
        w = self.config.online_window
        num_elites = self.elite_solutions.shape[0]
        elites = self._elites_for(wm_device, wm_dtype)
        descs = self._descs_for(wm_device, wm_dtype)
        anchor = self.world_model.state_delta_anchor
        nom_pol = self.nominal_policy
        use_nom_policy = nom_pol is not None
        nom_uses_raw = bool(use_nom_policy and getattr(nom_pol, "uses_raw_state", False))
        act_scale = self.policy_spec.action_scale

        def _nominal_row_action(z_row: Tensor, s_row: Tensor | None) -> Tensor:
            assert nom_pol is not None
            np_dev, np_dt = _module_device_dtype(nom_pol)
            if nom_uses_raw and s_row is not None:
                s_in = s_row if (np_dev is None or (s_row.device == np_dev and s_row.dtype == np_dt)) else s_row.to(device=np_dev, dtype=np_dt)
                out = torch.clamp(nom_pol(s_in, state=s_in), -act_scale, act_scale)
            else:
                z_in = z_row if (np_dev is None or (z_row.device == np_dev and z_row.dtype == np_dt)) else z_row.to(device=np_dev, dtype=np_dt)
                out = torch.clamp(nom_pol(z_in), -act_scale, act_scale)
            return out if (out.device == wm_device and out.dtype == wm_dtype) else out.to(device=wm_device, dtype=wm_dtype)

        if anchor is not None:
            k = self.world_model.config.ensemble_size
            adapted = bool(
                self.residual_adapter is not None
                and self.config.use_residual_adapter
                and self.residual_adapter.is_ready
                and self.residual_adapter.fit()
            )
            gamma_f = float(self.config.gamma)
            use_graph = (
                _can_use_cuda_graph(wm_device, wm_dtype, self.world_model, anchor, self.base_policy, nom_pol)
                and (
                    not adapted
                    or (
                        self.residual_adapter is not None
                        and self.residual_adapter._affine_gain is not None
                        and self.residual_adapter._affine_bias is not None
                    )
                )
            )
            if use_graph:
                key = (
                    _module_graph_version(self.world_model),
                    _module_graph_version(self.base_policy),
                    _module_graph_version(nom_pol) if use_nom_policy else 0,
                    num_elites,
                    w,
                    gamma_f,
                    wm_device,
                    wm_dtype,
                )
                runner = self._elite_eval_graphs.get(key)
                if runner is None:
                    if len(self._elite_eval_graphs) >= 8:
                        self._elite_eval_graphs.clear()
                    buf_s = torch.zeros((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                    buf_g = torch.ones((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                    buf_b = torch.zeros((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                    buf_out = torch.zeros((3, num_elites), device=wm_device, dtype=wm_dtype)
                    const_ones_g = torch.ones((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                    const_zeros_b = torch.zeros((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                    desc_k_static = descs.unsqueeze(0).expand(k, -1, -1)

                    def _body() -> None:
                        cur_s_k = buf_s.view(1, 1, -1).expand(k, num_elites, -1)
                        head_ret: Tensor | None = None
                        spreads_g: list[Tensor] = []
                        fac = 1.0
                        for step_i in range(w):
                            cur_z_k = self.world_model.encode(cur_s_k, detach=True)
                            cur_s_mean = cur_s_k.mean(dim=0)
                            cur_z_mean = cur_z_k.mean(dim=0)
                            act = self._batched_policy_actions(
                                elites,
                                cur_z_mean,
                                self.policy_spec,
                                base_policy=self.base_policy,
                                states=cur_s_mean,
                            )
                            if use_nom_policy:
                                assert nom_pol is not None
                                if nom_uses_raw:
                                    s_nom = cur_s_mean[self.nominal_niche : self.nominal_niche + 1]
                                    nom_act = torch.clamp(nom_pol(s_nom, state=s_nom), -act_scale, act_scale)
                                else:
                                    z_nom = cur_z_mean[self.nominal_niche : self.nominal_niche + 1]
                                    nom_act = torch.clamp(nom_pol(z_nom), -act_scale, act_scale)
                                act = act.clone()
                                act[self.nominal_niche] = nom_act.squeeze(0)
                            act_k = act.unsqueeze(0).expand(k, -1, -1)
                            step_r = self.world_model.predict_rewards_k(cur_z_k, act_k)
                            head_ret = step_r if step_i == 0 else (head_ret + fac * step_r)  # type: ignore[operator]
                            deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
                            cur_s_k = cur_s_k + (buf_g * deltas_k + buf_b)
                            spreads_g.append((cur_s_k / anchor.obs_std).std(dim=0, unbiased=False).mean(dim=-1))
                            fac *= gamma_f
                        assert head_ret is not None
                        final_z_k = self.world_model.encode(cur_s_k, detach=True)
                        head_ret = head_ret + fac * self.world_model.predict_values_k(final_z_k, desc_k_static)
                        buf_out[0].copy_(head_ret.mean(dim=0))
                        buf_out[1].copy_(head_ret.std(dim=0, unbiased=False))
                        buf_out[2].copy_(torch.stack(spreads_g, dim=0).mean(dim=0))

                    graph = _capture_cuda_graph(wm_device, _body)
                    runner = (
                        graph,
                        buf_s,
                        buf_g,
                        buf_b,
                        buf_out,
                        const_ones_g,
                        const_zeros_b,
                        elites,
                        descs,
                        desc_k_static,
                    )
                    self._elite_eval_graphs[key] = runner

                (
                    graph,
                    buf_s,
                    buf_g,
                    buf_b,
                    buf_out,
                    const_ones_g,
                    const_zeros_b,
                    _keep_elites,
                    _keep_descs,
                    _keep_desc_k,
                ) = runner  # type: ignore[misc]
                buf_s.copy_(s)
                if (
                    adapted
                    and self.residual_adapter is not None
                    and self.residual_adapter._affine_gain is not None
                    and self.residual_adapter._affine_bias is not None
                ):
                    buf_g.copy_(self.residual_adapter._affine_gain)
                    buf_b.copy_(self.residual_adapter._affine_bias)
                else:
                    buf_g.copy_(const_ones_g)
                    buf_b.copy_(const_zeros_b)
                graph.replay()
                out_np = buf_out.cpu().numpy()
                q_np = out_np[0].astype(np.float64)
                if self.calibrator is not None:
                    raw_np = self.calibrator.combine_spreads(w, out_np[1], out_np[2], self.uncertainty_source)
                    u_score = self.calibrator.scale(w, q_np, raw_np)
                else:
                    raw_np = self._select_raw_spread(buf_out[1], buf_out[2])
                    u_score = raw_np
                return q_np, u_score

            cur_s_k = s.view(1, 1, -1).expand(k, num_elites, -1)
            head_returns: Tensor | None = None
            spreads: list[Tensor] = []
            obs_std = anchor.obs_std.to(device=wm_device, dtype=wm_dtype)
            factor = 1.0
            for step_i in range(w):
                cur_z_k = self.world_model.encode(cur_s_k, detach=True)
                cur_s_mean = cur_s_k.mean(dim=0)
                cur_z_mean = cur_z_k.mean(dim=0)
                act = self._batched_policy_actions(
                    elites,
                    cur_z_mean,
                    self.policy_spec,
                    base_policy=self.base_policy,
                    states=cur_s_mean,
                )
                if use_nom_policy:
                    nom_act = _nominal_row_action(
                        cur_z_mean[self.nominal_niche : self.nominal_niche + 1],
                        cur_s_mean[self.nominal_niche : self.nominal_niche + 1],
                    )
                    act = act.clone()
                    act[self.nominal_niche] = nom_act.squeeze(0)
                act_k = act.unsqueeze(0).expand(k, -1, -1)
                step_r = self.world_model.predict_rewards_k(cur_z_k, act_k)
                head_returns = step_r if step_i == 0 else (head_returns + factor * step_r)  # type: ignore[operator]
                deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
                if adapted:
                    assert self.residual_adapter is not None
                    cur_s_k = cur_s_k + self.residual_adapter.apply_dynamics_correction(
                        deltas_k, cur_s_k, act_k
                    )
                else:
                    cur_s_k = cur_s_k + deltas_k
                spreads.append((cur_s_k / obs_std).std(dim=0, unbiased=False).mean(dim=-1))
                factor *= gamma_f
            assert head_returns is not None
            final_z_k = self.world_model.encode(cur_s_k, detach=True)
            desc_k = descs.unsqueeze(0).expand(k, -1, -1)
            head_returns = head_returns + factor * self.world_model.predict_values_k(final_z_k, desc_k)
            packed = torch.stack(
                [head_returns.mean(dim=0), head_returns.std(dim=0, unbiased=False), torch.stack(spreads, dim=0).mean(dim=0)],
                dim=0,
            ).cpu().numpy()
            q_np = packed[0].astype(np.float64)
            if self.calibrator is not None:
                raw_np = self.calibrator.combine_spreads(w, packed[1], packed[2], self.uncertainty_source)
                u_score = self.calibrator.scale(w, q_np, raw_np)
            else:
                raw_np = self._select_raw_spread(head_returns.std(dim=0, unbiased=False), torch.stack(spreads, dim=0).mean(dim=0))
                u_score = raw_np
            return q_np, u_score

        cur_z = self.world_model.encode(s.unsqueeze(0), detach=True).expand(num_elites, -1)
        actions_list: list[Tensor] = []
        s_step0 = s.unsqueeze(0).expand(num_elites, -1)
        for step in range(w):
            step_s = s_step0 if step == 0 else None
            act = self._batched_policy_actions(
                elites,
                cur_z,
                self.policy_spec,
                base_policy=self.base_policy,
                states=step_s,
            )
            if use_nom_policy:
                nom_s = None if step_s is None else step_s[self.nominal_niche : self.nominal_niche + 1]
                nom_act = _nominal_row_action(
                    cur_z[self.nominal_niche : self.nominal_niche + 1],
                    nom_s,
                )
                act = act.clone()
                act[self.nominal_niche] = nom_act.squeeze(0)
            actions_list.append(act)
            cur_z = self.world_model.step_canonical_latent(cur_z, act)

        actions = torch.stack(actions_list, dim=1)
        stats = self.world_model.rollout_return_stats(
            s.unsqueeze(0).expand(num_elites, -1), actions, descs, gamma=self.config.gamma
        )
        raw_np = self._select_raw_spread(stats.value_spread, stats.state_delta_spread)
        q_np = stats.mean_return.detach().cpu().numpy().astype(np.float64)
        u_score = self.calibrator.scale(w, q_np, raw_np) if self.calibrator is not None else raw_np
        return q_np, u_score

    @torch.no_grad()
    def _select_elite_ucb_with_scores(
        self,
        state: Tensor,
        tau_oos: float | None = None,
        exclude_niche: int | None = None,
        *,
        update_counts: bool = False,
    ) -> tuple[int, float, float, float]:
        """Single-pass UCB elite selection returning (best_idx, min_u, best_ucb, current_ucb)."""
        q_np, u_score = self._evaluate_elites(state)
        best_idx, min_u, safe_scores = _select_ucb_index_with_scores(
            q_np,
            u_score,
            self._ucb_counts,
            self._step,
            self.config,
            tau_oos=tau_oos,
            exclude_niche=exclude_niche,
            update_counts=update_counts,
        )
        return best_idx, min_u, float(safe_scores[best_idx]), float(safe_scores[self._active_niche])

    @torch.no_grad()
    def select_elite_ucb(
        self,
        state: Tensor,
        tau_oos: float | None = None,
        exclude_niche: int | None = None,
    ) -> tuple[int, float]:
        """Score all K archive elite policies via parallel w-step rollouts and UCB."""
        best_idx, min_u, _, _ = self._select_elite_ucb_with_scores(
            state, tau_oos=tau_oos, exclude_niche=exclude_niche, update_counts=True
        )
        return best_idx, min_u

    def _elite_action(self, state: Tensor, elite_idx: int) -> Tensor:
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype)
        scale = self.policy_spec.action_scale

        if elite_idx == self.nominal_niche and self.nominal_policy is not None:
            nom_pol = self.nominal_policy
            uses_raw = bool(getattr(nom_pol, "uses_raw_state", False))
            if _can_use_cuda_graph(wm_device, wm_dtype, self.world_model if not uses_raw else None, nom_pol):
                key = (
                    _module_graph_version(self.world_model) if not uses_raw else 0,
                    _module_graph_version(nom_pol),
                    uses_raw,
                    wm_device,
                    wm_dtype,
                )
                if self._s1_nom_graph is None or self._s1_nom_graph[0] != key:
                    buf_s = torch.zeros((1, self.world_model.state_dim), device=wm_device, dtype=wm_dtype)
                    buf_act = torch.zeros((self.policy_spec.action_dim,), device=wm_device, dtype=wm_dtype)

                    def _body() -> None:
                        if uses_raw:
                            act_g = torch.clamp(nom_pol(buf_s, state=buf_s), -scale, scale)
                        else:
                            z_g = self.world_model.encode(buf_s, detach=True)
                            act_g = torch.clamp(nom_pol(z_g), -scale, scale)
                        buf_act.copy_(act_g.reshape(self.policy_spec.action_dim))

                    graph = _capture_cuda_graph(wm_device, _body)
                    self._s1_nom_graph = (key, graph, buf_s, buf_act)
                _, graph, buf_s, buf_act = self._s1_nom_graph
                buf_s[0].copy_(s)
                graph.replay()  # type: ignore[union-attr]
                return buf_act.clone()  # type: ignore[union-attr]

            s_in = s.unsqueeze(0)
            np_dev, np_dt = _module_device_dtype(nom_pol)
            if uses_raw:
                s_np = s_in if (np_dev is None or (s_in.device == np_dev and s_in.dtype == np_dt)) else s_in.to(device=np_dev, dtype=np_dt)
                return torch.clamp(nom_pol(s_np, state=s_np), -scale, scale).to(device=wm_device, dtype=wm_dtype).reshape(self.policy_spec.action_dim)
            z = self.world_model.encode(s_in, detach=True)
            z_np = z if (np_dev is None or (z.device == np_dev and z.dtype == np_dt)) else z.to(device=np_dev, dtype=np_dt)
            return torch.clamp(nom_pol(z_np), -scale, scale).to(device=wm_device, dtype=wm_dtype).reshape(self.policy_spec.action_dim)

        elites_wm = self._elites_for(wm_device, wm_dtype)
        param = elites_wm[elite_idx]
        if _can_use_cuda_graph(wm_device, wm_dtype, self.world_model, self.base_policy):
            key = (
                _module_graph_version(self.world_model),
                _module_graph_version(self.base_policy),
                wm_device,
                wm_dtype,
            )
            if self._s1_elite_graph is None or self._s1_elite_graph[0] != key:
                buf_s = torch.zeros((1, self.world_model.state_dim), device=wm_device, dtype=wm_dtype)
                buf_p = torch.zeros((self.policy_spec.param_dim,), device=wm_device, dtype=wm_dtype)
                buf_act = torch.zeros((self.policy_spec.action_dim,), device=wm_device, dtype=wm_dtype)

                def _body() -> None:
                    z_g = self.world_model.encode(buf_s, detach=True)
                    act_g = self._single_policy_action(
                        buf_p, z_g, self.policy_spec, base_policy=self.base_policy, state=buf_s
                    )
                    buf_act.copy_(act_g.reshape(self.policy_spec.action_dim))

                graph = _capture_cuda_graph(wm_device, _body)
                self._s1_elite_graph = (key, graph, buf_s, buf_p, buf_act)
            _, graph, buf_s, buf_p, buf_act = self._s1_elite_graph
            buf_s[0].copy_(s)
            buf_p.copy_(param)
            graph.replay()  # type: ignore[union-attr]
            return buf_act.clone()  # type: ignore[union-attr]

        s_in = s.unsqueeze(0)
        z = self.world_model.encode(s_in, detach=True)
        return self._single_policy_action(
            param, z, self.policy_spec, base_policy=self.base_policy, state=s_in
        ).reshape(self.policy_spec.action_dim)

    def _plan_s2(self, s: Tensor, niche_idx: int) -> tuple[Tensor, bool]:
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        desc = self._descs_for(wm_device, wm_dtype)[niche_idx]
        horizon = self.config.mppi_horizon
        apply_res = bool(
            self.config.use_residual_adapter
            and self.residual_adapter is not None
            and self.residual_adapter.is_ready
            and self.residual_adapter.fit()
        )
        warm_prior: Tensor | None = None
        if niche_idx == self.nominal_niche and self.nominal_policy is not None:
            nom_pol = self.nominal_policy
            scale = self.policy_spec.action_scale

            def _call_nom(z: Tensor, state: Tensor | None = None) -> Tensor:
                np_dev, np_dt = _module_device_dtype(nom_pol)
                use_raw = state is not None and getattr(nom_pol, "uses_raw_state", False)
                if use_raw:
                    assert state is not None
                    s_in = state if (np_dev is None or (state.device == np_dev and state.dtype == np_dt)) else state.to(device=np_dev, dtype=np_dt)
                    act = nom_pol(s_in, state=s_in)
                else:
                    z_in = z if (np_dev is None or (z.device == np_dev and z.dtype == np_dt)) else z.to(device=np_dev, dtype=np_dt)
                    act = nom_pol(z_in)
                act = torch.clamp(act, -scale, scale)
                return act if (act.device == wm_device and act.dtype == wm_dtype) else act.to(device=wm_device, dtype=wm_dtype)

            warm_prior = _rollout_warmstart_policy_fast(
                self.world_model,
                s,
                horizon,
                base_policy=nom_pol,
                actor=None,
                descriptor=None,
                use_base=True,
                action_scale=scale,
                residual_adapter=self.residual_adapter,
                apply_res=apply_res,
                call_base_fn=_call_nom,
            )
        else:
            # Roll out the selected elite policy over the MPPI horizon as a matched warm-start prior.
            anchor = self.world_model.state_delta_anchor
            warm_actions: list[Tensor] = []
            cur_s = s
            for _ in range(horizon):
                act_t = self._elite_action(cur_s, niche_idx)
                warm_actions.append(act_t)
                if anchor is not None:
                    delta_t, _ = anchor.predict_stats(cur_s.unsqueeze(0), act_t.unsqueeze(0))
                    delta_t = delta_t.squeeze(0)
                    if apply_res and self.residual_adapter is not None:
                        delta_t = self.residual_adapter.apply_dynamics_correction(
                            delta_t.unsqueeze(0), cur_s.unsqueeze(0), act_t.unsqueeze(0)
                        ).squeeze(0)
                    cur_s = cur_s + delta_t
            warm_prior = torch.stack(warm_actions, dim=0)

        action, adapted, mean_plan = run_mppi_plan_with_mean(
            world_model=self.world_model,
            state=s,
            descriptor=desc,
            config=self.config,
            residual_adapter=self.residual_adapter,
            adapt_residual=self.config.use_residual_adapter,
            beta_uncertainty=self.config.mppi_beta_uncertainty,
            action_scale=self.policy_spec.action_scale,
            init_mean=warm_prior,
            action_prior=warm_prior,
            action_prior_weight=self.config.mppi_action_prior_weight,
            noise_sigma=self.config.mppi_noise_sigma,
        )
        self._s2_action_queue.clear()
        stride = max(1, int(getattr(self.config, "s2_replan_stride", 1)))
        for step_idx in range(1, min(stride, int(mean_plan.shape[0]))):
            self._s2_action_queue.append(mean_plan[step_idx].detach())
        self._s2_last_adapted = bool(adapted)
        return action, adapted

    @torch.no_grad()
    def act(self, state: Tensor) -> tuple[Tensor, StepInfo]:
        t0 = time.perf_counter()
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype, require_finite=True)
        self._step += 1
        w = self.config.online_window

        if self.calibrator is None:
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

        should_check = len(self._window) >= w and self._steps_since_check >= w
        details = self._compute_td_residual_details(s) if should_check else None
        if details is not None:
            self._steps_since_check = 0
        if details is None:
            if self._in_alert and self.allow_system2:
                if self._s2_action_queue:
                    action = self._s2_action_queue.popleft()
                    adapted = self._s2_last_adapted
                else:
                    action, adapted = self._plan_s2(s, self._active_niche)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return action, StepInfo("system2_ra_mppi", self._active_niche, None, None, None, adapted, elapsed_ms)
            self._s2_action_queue.clear()
            action = self._elite_action(s, self._active_niche)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system1", self._active_niche, None, None, None, False, elapsed_ms)

        td_res, thresh, pred_ret, raw_td_res, raw_spread_scalar, mean_dyn_rmse = details
        table = self.calibrator.get_table(w)
        on_nominal = self._active_niche == self.nominal_niche
        use_dyn_for_cusum = (
            (mean_dyn_rmse is not None)
            and on_nominal
            and (table.cal_scores is None or self._step > 2 * w)
        )
        cusum_dyn_rmse = mean_dyn_rmse if use_dyn_for_cusum else None
        p_val = self.calibrator.conformal_p_value(
            w, pred_ret, raw_td_res, raw_spread_scalar, dyn_rmse=cusum_dyn_rmse
        )
        if p_val is not None and math.isfinite(p_val):
            kappa = self.config.conformal_cusum_kappa
            drift = self.config.conformal_cusum_drift
            log_e = math.log(kappa * (max(float(p_val), 0.005) ** (kappa - 1.0)))
            self._cusum_score = float(
                min(max(self._cusum_score + log_e - drift, 0.0), self.config.conformal_cusum_max)
            )

        single_violation = td_res > thresh
        cal_dyn_med = _table_cal_dyn_median(table)
        if self._cusum_score >= self.config.conformal_cusum_threshold:
            if on_nominal and table.cal_dyn_errs is not None and mean_dyn_rmse is not None:
                cusum_alert = mean_dyn_rmse > cal_dyn_med
            else:
                cusum_alert = True
        else:
            cusum_alert = False

        if self._in_alert:
            if (not single_violation) and (self._cusum_score < self.config.conformal_cusum_threshold):
                self._in_alert = False
                self._violation_streak = 0
                self._cusum_score = 0.0
                self._s2_action_queue.clear()
                self._s2_last_adapted = False
                confirmed_violation = False
            else:
                confirmed_violation = True
        else:
            if single_violation:
                self._violation_streak += 1
                self._post_switch_clean_windows = 0
            else:
                self._violation_streak = 0
            if cusum_alert:
                self._post_switch_clean_windows = 0
            confirmed_violation = cusum_alert or (self._violation_streak >= self.config.confirm_windows)

        if not confirmed_violation:
            self._s2_action_queue.clear()
            self._s2_last_adapted = False
            if (
                (not single_violation)
                and (not cusum_alert)
                and (self._active_niche != self.nominal_niche or self._switched_from_nominal)
            ):
                self._post_switch_clean_windows += 1
                if self._post_switch_clean_windows >= self.config.rollback_clean_windows:
                    self._switched_from_nominal = False
                    if self._active_niche != self.nominal_niche:
                        q_np, u_score = self._evaluate_elites(s)
                        disc_counts = self._ucb_counts * self.config.ucb_discount
                        safe_scores = _compute_ucb_scores_vector(
                            q_np, u_score, disc_counts, self._step, self.config
                        )
                        tau_oos = self.config.tau_oos_multiplier * self.calibrator.u_max(w)
                        nom_ok = bool(
                            np.isfinite(u_score[self.nominal_niche])
                            and u_score[self.nominal_niche] <= tau_oos
                        )
                        nom_score = safe_scores[self.nominal_niche]
                        cur_score = safe_scores[self._active_niche]
                        nom_beats = (
                            (nom_score >= cur_score + self.config.switch_margin)
                            if (self.config.switch_margin is not None and self.config.switch_margin > 0.0)
                            else (nom_score > cur_score)
                        )
                        if nom_ok and nom_beats:
                            self._ucb_counts *= self.config.ucb_discount
                            self._ucb_counts[self.nominal_niche] += 1.0
                            self._active_niche = self.nominal_niche
                            self._switched_from_nominal = False
                            self._post_switch_clean_windows = 0
                            self._window.clear()
                            self._dyn_rmse_window.clear()
                            self._steps_since_check = 0
                            self._violation_streak = 0
                            self._in_alert = False
                            self._cusum_score = 0.0
                            self._s2_action_queue.clear()
                            self._s2_last_adapted = False
                            action = self._elite_action(s, self._active_niche)
                            elapsed_ms = (time.perf_counter() - t0) * 1000.0
                            return action, StepInfo(
                                "niche_switch",
                                self._active_niche,
                                td_res,
                                thresh,
                                float(u_score[self.nominal_niche]),
                                False,
                                elapsed_ms,
                            )
            action = self._elite_action(s, self._active_niche)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system1", self._active_niche, td_res, thresh, None, False, elapsed_ms)

        dyn_med = cal_dyn_med

        if (
            self.allow_system2
            and self._switched_from_nominal
            and self._post_switch_clean_windows < self.config.rollback_clean_windows
        ):
            if not self._in_alert and self.residual_adapter is not None:
                self.residual_adapter.flush_stale_nominal(dyn_med, min_keep=min(len(self._window), w))
            self._in_alert = True
            if self._s2_action_queue:
                action = self._s2_action_queue.popleft()
                adapted = self._s2_last_adapted
            else:
                action, adapted = self._plan_s2(s, self._active_niche)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system2_ra_mppi", self._active_niche, td_res, thresh, None, adapted, elapsed_ms)

        if not self._in_alert and self.residual_adapter is not None:
            self.residual_adapter.flush_stale_nominal(dyn_med, min_keep=min(len(self._window), w))

        tau_oos = self.config.tau_oos_multiplier * self.calibrator.u_max(w)
        exclude_niche = self._active_niche if self.elite_solutions.shape[0] > 1 else None
        best_idx, min_u_cal, best_ucb, current_ucb = self._select_elite_ucb_with_scores(
            s, tau_oos=tau_oos, exclude_niche=exclude_niche
        )

        margin_rejected = (
            self.config.switch_margin is not None
            and best_ucb < current_ucb + self.config.switch_margin
        )
        if self.allow_system2 and (
            self.elite_solutions.shape[0] <= 1
            or best_idx == self._active_niche
            or min_u_cal > tau_oos
            or margin_rejected
        ):
            self._in_alert = True
            warm_niche = best_idx if (min_u_cal <= tau_oos and best_ucb > current_ucb) else self._active_niche
            if self._s2_action_queue:
                action = self._s2_action_queue.popleft()
                adapted = self._s2_last_adapted
            else:
                action, adapted = self._plan_s2(s, warm_niche)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system2_ra_mppi", self._active_niche, td_res, thresh, min_u_cal, adapted, elapsed_ms)

        self._ucb_counts *= self.config.ucb_discount
        self._ucb_counts[best_idx] += 1.0
        self._active_niche = best_idx
        self._switched_from_nominal = (self._active_niche != self.nominal_niche)
        self._post_switch_clean_windows = 0
        self._window.clear()
        self._dyn_rmse_window.clear()
        self._steps_since_check = 0
        self._violation_streak = 0
        self._in_alert = False
        self._cusum_score = 0.0
        self._s2_action_queue.clear()
        self._s2_last_adapted = False
        action = self._elite_action(s, self._active_niche)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return action, StepInfo("niche_switch", self._active_niche, td_res, thresh, min_u_cal, False, elapsed_ms)


class OnlineSGDDynamicsAdapter(ResidualDynamicsAdapter):
    """Online residual-MLP dynamics adapter trained via multi-step AdamW on the rolling buffer.

    Benchmarks diagonal-affine ridge adaptation against a richer nonlinear online dynamics adapter
    sharing the exact same rolling transition buffer and bounded-rollout safety clamp.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        buffer_size: int = 48,
        min_steps: int = 10,
        ridge_lambda: float = 1e-2,
        delta_std: Tensor | None = None,
        *,
        hidden_dim: int = 32,
        lr: float = 3e-3,
        steps_per_fit: int = 4,
        weight_decay: float = 1e-3,
        grad_clip: float = 5.0,
        seed: int = 42,
    ) -> None:
        if hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4; got {hidden_dim}.")
        if lr <= 0.0 or not math.isfinite(lr):
            raise ValueError(f"lr must be finite and > 0; got {lr}.")
        if steps_per_fit < 1:
            raise ValueError(f"steps_per_fit must be >= 1; got {steps_per_fit}.")
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            buffer_size=buffer_size,
            min_steps=min_steps,
            ridge_lambda=ridge_lambda,
            delta_std=delta_std,
        )
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.steps_per_fit = int(steps_per_fit)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self.seed = int(seed)
        self._net: nn.Sequential | None = None
        self._opt: torch.optim.Optimizer | None = None
        self._in_mean: Tensor | None = None
        self._in_std: Tensor | None = None
        self._out_scale: Tensor | None = None
        self._clip_half: Tensor | None = None
        self._fit_ready: bool = False

    def _build_net(self, device: torch.device, dtype: torch.dtype) -> nn.Sequential:
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        in_dim = self.state_dim + self.action_dim
        l1 = nn.Linear(in_dim, self.hidden_dim)
        l2 = nn.Linear(self.hidden_dim, self.state_dim)
        with torch.no_grad():
            bound = 1.0 / math.sqrt(in_dim)
            l1.weight.uniform_(-bound, bound, generator=gen)
            l1.bias.zero_()
            l2.weight.zero_()
            l2.bias.zero_()
        return nn.Sequential(l1, nn.SiLU(), l2).to(device=device, dtype=dtype)

    def _invalidate_fit(self) -> None:
        super()._invalidate_fit()
        self._fit_ready = False

    def reset(self) -> None:
        super().reset()
        self._net = None
        self._opt = None
        self._in_mean = None
        self._in_std = None
        self._out_scale = None
        self._clip_half = None
        self._fit_ready = False

    def fit(self) -> bool:
        """Update the residual MLP on the active chronological rolling buffer via online AdamW."""
        if not self.is_ready:
            self._invalidate_fit()
            self._dirty = False
            return False
        if not self._dirty and self._fit_ready and self._net is not None:
            return True

        active_slots = self._active_slots()
        if all(self._rew_valid[slot] for slot in active_slots):
            if any(self._rew_pending[slot] for slot in active_slots):
                self._resolve_pending_rewards(active_slots)
            n_rew = len(active_slots)
            mean_rr = float(sum(float(self._rew_res_buf[slot]) for slot in active_slots) / n_rew)
            shrink = n_rew / (n_rew + float(self.ridge_lambda))
            self._reward_offset = float(max(min(shrink * mean_rr, 20.0), -20.0))
        else:
            self._reward_offset = 0.0

        assert self._s_buf is not None
        assert self._a_buf is not None
        assert self._r_buf is not None
        # Disable diagonal-affine fast paths so rollout callers invoke apply_dynamics_correction().
        self._affine_gain = None
        self._affine_bias = None
        self._weights = None
        self._clip_min = None
        self._clip_max = None

        states = self._chrono_slice(self._s_buf).detach()
        actions = self._chrono_slice(self._a_buf).detach()
        targets = self._chrono_slice(self._r_buf).detach()
        device, dtype = states.device, states.dtype

        x_raw = torch.cat([states, actions], dim=-1)
        in_mean = x_raw.mean(dim=0)
        in_std = torch.clamp(x_raw.std(dim=0, unbiased=False), min=1e-2)
        x_norm = torch.clamp((x_raw - in_mean) / in_std, -10.0, 10.0)

        if self._delta_std is not None:
            out_scale = torch.clamp(
                self._delta_std.detach().to(device=device, dtype=dtype).reshape(self.state_dim),
                min=1e-4,
            )
            clip_half = 2.5 * out_scale
        else:
            out_scale = torch.clamp(targets.std(dim=0, unbiased=False), min=1e-3)
            clip_half = torch.clamp(2.5 * targets.abs().max(dim=0).values, min=1e-2)
        y_norm = torch.clamp(targets / out_scale, -5.0, 5.0)

        if self._net is None:
            self._net = self._build_net(device, dtype)
            self._opt = torch.optim.AdamW(
                self._net.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
        else:
            first_p = next(self._net.parameters())
            if first_p.device != device or first_p.dtype != dtype:
                self._net = self._net.to(device=device, dtype=dtype)
                self._opt = torch.optim.AdamW(
                    self._net.parameters(), lr=self.lr, weight_decay=self.weight_decay
                )

        assert self._opt is not None
        with torch.enable_grad():
            for _ in range(self.steps_per_fit):
                self._opt.zero_grad(set_to_none=True)
                pred = self._net(x_norm)
                loss = torch.mean((pred - y_norm) ** 2)
                loss.backward()
                nn.utils.clip_grad_norm_(self._net.parameters(), self.grad_clip)
                self._opt.step()

        self._in_mean = in_mean.detach()
        self._in_std = in_std.detach()
        self._out_scale = out_scale.detach()
        self._clip_half = clip_half.detach()
        self._fit_ready = True
        self._dirty = False
        return True

    def predict_correction(self, state: Tensor, action: Tensor) -> Tensor:
        if state.ndim < 1 or state.shape[-1] != self.state_dim:
            raise ValueError(
                f"state must have trailing dim {self.state_dim}; got shape {tuple(state.shape)}."
            )
        if action.ndim < 1 or action.shape[-1] != self.action_dim:
            raise ValueError(
                f"action must have trailing dim {self.action_dim}; got shape {tuple(action.shape)}."
            )
        if state.shape[:-1] != action.shape[:-1]:
            raise ValueError(
                f"state leading shape {tuple(state.shape[:-1])} != action leading shape {tuple(action.shape[:-1])}."
            )
        if self._dirty:
            self.fit()
        if (
            not self._fit_ready
            or self._net is None
            or self._in_mean is None
            or self._in_std is None
            or self._out_scale is None
            or self._clip_half is None
        ):
            return torch.zeros_like(state)

        p = next(self._net.parameters())
        dev, dt = p.device, p.dtype
        s_in = state if (state.device == dev and state.dtype == dt) else state.to(device=dev, dtype=dt)
        a_in = action if (action.device == dev and action.dtype == dt) else action.to(device=dev, dtype=dt)
        with torch.no_grad():
            x_raw = torch.cat([s_in, a_in], dim=-1)
            x_norm = torch.clamp((x_raw - self._in_mean) / self._in_std, -10.0, 10.0)
            delta = self._net(x_norm) * self._out_scale
            delta = torch.clamp(delta, -self._clip_half, self._clip_half)
        if delta.device != state.device or delta.dtype != state.dtype:
            delta = delta.to(device=state.device, dtype=state.dtype)
        return delta


class _EliteBankActor(nn.Module):
    """Explicit elite parameter bank exposing the LatentActor interface for single-factor MPR ablation."""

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
        # General batch size: match each row's descriptor to its closest archive elite.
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
    """Single-factor distillation ablation: identical to DualProcessAgent except explicit elites replace LatentActor.

    Shares the exact ShiftDetector, Tier2Selector, Eq. 13 horizon-normalized adapted niche scoring,
    ResidualDynamicsAdapter, cell-0 nominal_policy, rollback/probing, and Tier 3 RA-MPPI solver.
    """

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
    ) -> None:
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
        wm_device, wm_dtype = _world_model_device_dtype(world_model)
        elite_actor = _EliteBankActor(
            solutions.to(device=wm_device, dtype=wm_dtype),
            descriptors.to(device=wm_device, dtype=wm_dtype),
            policy_spec,
            base_policy=base_policy,
        ).to(device=wm_device, dtype=wm_dtype)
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
