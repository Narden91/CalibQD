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
from numpy.typing import ArrayLike
from torch import Tensor

from calibqd.agent import (
    DualProcessAgent,
    ResidualDynamicsAdapter,
    StepInfo,
    _align_flat_tensor,
    _world_model_device_dtype,
    compute_state_delta_residual_and_nominal,
    compute_window_td_residual,
    run_mppi_plan,
    select_ucb_index,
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
    """Runs MPPI on every step (TD-MPC2-style if beta_uncertainty=0, SODA-MPC-style if >0)."""

    def __init__(
        self,
        world_model: ValueEnsemble,
        descriptor: ArrayLike | Tensor,
        config: AgentConfig | None = None,
        beta_uncertainty: float | None = None,
        adapt_residual: bool = False,
        action_scale: float = 1.0,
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
        self.residual_adapter: ResidualDynamicsAdapter | None = (
            ResidualDynamicsAdapter(
                state_dim=world_model.state_dim,
                action_dim=world_model.action_dim,
                buffer_size=self.config.residual_buffer_size,
                min_steps=self.config.residual_min_steps,
                ridge_lambda=self.config.ridge_lambda,
            )
            if self.adapt_residual
            else None
        )
        self._active_niche = 0
        self._step = 0

    def reset_episode(self, initial_niche: int = 0) -> None:
        if self.residual_adapter is not None:
            self.residual_adapter.reset()
        self._active_niche = int(initial_niche)
        self._step = 0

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
        if self.residual_adapter is None:
            return
        residual, nom_delta = compute_state_delta_residual_and_nominal(self.world_model, s, a, ns)
        self.residual_adapter.add(
            s,
            a,
            residual,
            nom_delta=nom_delta if self.world_model.state_delta_anchor is not None else None,
        )

    @torch.no_grad()
    def act(self, state: Tensor) -> tuple[Tensor, StepInfo]:
        t0 = time.perf_counter()
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype, require_finite=True)
        self._step += 1
        action, adapted = run_mppi_plan(
            world_model=self.world_model,
            state=s,
            descriptor=self.descriptor.to(device=wm_device, dtype=wm_dtype),
            config=self.config,
            residual_adapter=self.residual_adapter,
            adapt_residual=self.adapt_residual,
            beta_uncertainty=self.beta_uncertainty,
            action_scale=self.action_scale,
        )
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
        z = self.world_model.encode(s.unsqueeze(0), detach=True)
        action = self._single_policy_action(
            self._param_for(z), z, self.policy_spec, base_policy=self.base_policy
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
        if uncertainty_source not in {"value", "state_delta", "max"}:
            raise ValueError("uncertainty_source must be 'value', 'state_delta', or 'max'.")
        if uncertainty_source in {"state_delta", "max"} and world_model.state_delta_anchor is None:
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
        self._batched_policy_actions = batched_policy_actions
        self._single_policy_action = single_policy_action

        self.residual_adapter: ResidualDynamicsAdapter | None = (
            ResidualDynamicsAdapter(
                state_dim=world_model.state_dim,
                action_dim=world_model.action_dim,
                buffer_size=self.config.residual_buffer_size,
                min_steps=self.config.residual_min_steps,
                ridge_lambda=self.config.ridge_lambda,
            )
            if self.allow_system2
            else None
        )
        self._window: deque[tuple[Tensor, Tensor, float]] = deque(maxlen=self.config.online_window)
        self._ucb_counts = np.zeros(solutions.shape[0], dtype=np.float64)
        self._active_niche = 0
        self._step = 0
        self._steps_since_check = 0
        self._violation_streak = 0
        self._in_alert = False

    def reset_episode(self, initial_niche: int = 0) -> None:
        if not 0 <= initial_niche < self.elite_solutions.shape[0]:
            raise ValueError(
                f"initial_niche {initial_niche} out of range [0, {self.elite_solutions.shape[0]})."
            )
        self._window.clear()
        if self.residual_adapter is not None:
            self.residual_adapter.reset()
        self._ucb_counts.fill(0.0)
        self._active_niche = int(initial_niche)
        self._step = 0
        self._steps_since_check = 0
        self._violation_streak = 0
        self._in_alert = False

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
        if self.residual_adapter is not None:
            residual, nom_delta = compute_state_delta_residual_and_nominal(self.world_model, s, a, ns)
            self.residual_adapter.add(
                s,
                a,
                residual,
                nom_delta=nom_delta if self.world_model.state_delta_anchor is not None else None,
            )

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
        return np.maximum(val_np, dyn_np)

    @torch.no_grad()
    def compute_td_residual(self, current_state: Tensor) -> tuple[float, float] | None:
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        cur_s = _align_flat_tensor(
            current_state, self.world_model.state_dim, "current_state", wm_device, wm_dtype
        )
        if self.calibrator is None:
            return None
        return compute_window_td_residual(
            world_model=self.world_model,
            calibrator=self.calibrator,
            window=self._window,
            descriptor=self.elite_descriptors[self._active_niche],
            current_state=cur_s,
            config=self.config,
            uncertainty_source=self.uncertainty_source,
        )

    @torch.no_grad()
    def select_elite_ucb(
        self,
        state: Tensor,
        tau_oos: float | None = None,
        exclude_niche: int | None = None,
    ) -> tuple[int, float]:
        """Score all K archive elite policies via parallel w-step latent rollouts and UCB."""
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype)
        w = self.config.online_window
        num_elites = self.elite_solutions.shape[0]
        elites = self.elite_solutions.to(device=wm_device, dtype=wm_dtype)
        descs = self.elite_descriptors.to(device=wm_device, dtype=wm_dtype)
        cur_z = self.world_model.encode(s.unsqueeze(0), detach=True).expand(num_elites, -1)

        actions_list: list[Tensor] = []
        for _ in range(w):
            act = self._batched_policy_actions(elites, cur_z, self.policy_spec, base_policy=self.base_policy)
            actions_list.append(act)
            cur_z = self.world_model.step_canonical_latent(cur_z, act)

        actions = torch.stack(actions_list, dim=1)
        stats = self.world_model.rollout_return_stats(
            s.unsqueeze(0).expand(num_elites, -1), actions, descs, gamma=self.config.gamma
        )
        raw_np = self._select_raw_spread(stats.value_spread, stats.state_delta_spread)
        q_np = stats.mean_return.detach().cpu().numpy()
        u_score = self.calibrator.scale(w, q_np, raw_np) if self.calibrator is not None else raw_np
        return select_ucb_index(
            q_np,
            u_score,
            self._ucb_counts,
            self._step,
            self.config,
            tau_oos=tau_oos,
            exclude_niche=exclude_niche,
        )

    def _elite_action(self, state: Tensor, elite_idx: int) -> Tensor:
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype)
        z = self.world_model.encode(s.unsqueeze(0), detach=True)
        param = self.elite_solutions[elite_idx].to(device=wm_device, dtype=wm_dtype)
        return self._single_policy_action(
            param, z, self.policy_spec, base_policy=self.base_policy
        ).reshape(
            self.policy_spec.action_dim
        )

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

        should_check = len(self._window) >= w and (self._steps_since_check >= w or self._in_alert)
        residual_check = self.compute_td_residual(s) if should_check else None
        if residual_check is not None:
            self._steps_since_check = 0
        if residual_check is None or residual_check[0] <= residual_check[1]:
            if residual_check is not None:
                self._in_alert = False
                self._violation_streak = 0
            action = self._elite_action(s, self._active_niche)
            td_res, thresh = residual_check if residual_check is not None else (None, None)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system1", self._active_niche, td_res, thresh, None, False, elapsed_ms)

        td_res, thresh = residual_check
        self._violation_streak += 1
        if not self._in_alert and self._violation_streak < self.config.confirm_windows:
            action = self._elite_action(s, self._active_niche)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system1", self._active_niche, td_res, thresh, None, False, elapsed_ms)

        tau_oos = self.config.tau_oos_multiplier * self.calibrator.u_max(w)
        exclude_niche = self._active_niche if self.elite_solutions.shape[0] > 1 else None
        best_idx, min_u_cal = self.select_elite_ucb(s, tau_oos=tau_oos, exclude_niche=exclude_niche)

        if self.allow_system2 and min_u_cal > tau_oos:
            self._in_alert = True
            desc = self.elite_descriptors[best_idx].to(device=s.device, dtype=s.dtype)
            action, adapted = run_mppi_plan(
                world_model=self.world_model,
                state=s,
                descriptor=desc,
                config=self.config,
                residual_adapter=self.residual_adapter,
                adapt_residual=self.config.use_residual_adapter,
                beta_uncertainty=self.config.mppi_beta_uncertainty,
                action_scale=self.policy_spec.action_scale,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system2_ra_mppi", best_idx, td_res, thresh, min_u_cal, adapted, elapsed_ms)

        self._active_niche = best_idx
        self._window.clear()
        self._steps_since_check = 0
        self._violation_streak = 0
        self._in_alert = False
        action = self._elite_action(s, self._active_niche)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return action, StepInfo("niche_switch", self._active_niche, td_res, thresh, min_u_cal, False, elapsed_ms)
