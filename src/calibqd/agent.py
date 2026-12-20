"""Three-tier online dual-process controller with rolling ridge-adapted RA-MPPI."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from calibqd.config import AgentConfig
from calibqd.conformal import MondrianEnsembleCalibrator
from calibqd.policy import LatentActor
from calibqd.world_model import ValueEnsemble


@dataclass(frozen=True)
class StepInfo:
    mode: str
    active_niche: int
    td_residual: float | None
    threshold: float | None
    min_archive_uncertainty: float | None
    residual_adapted: bool
    step_ms: float = 0.0


class ResidualDynamicsAdapter:
    """Rolling-buffer ridge regression patching local state-transition residuals in < 2 ms."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        buffer_size: int = 48,
        min_steps: int = 10,
        ridge_lambda: float = 1e-2,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.min_steps = min_steps
        self.ridge_lambda = ridge_lambda
        self._buffer: deque[tuple[Tensor, Tensor, Tensor]] = deque(maxlen=buffer_size)
        self._weights: Tensor | None = None
        self._clip_min: Tensor | None = None
        self._clip_max: Tensor | None = None
        self._dirty = False

    def __len__(self) -> int:
        return len(self._buffer)

    @property
    def is_ready(self) -> bool:
        return len(self._buffer) >= self.min_steps

    def reset(self) -> None:
        self._buffer.clear()
        self._weights = None
        self._clip_min = None
        self._clip_max = None
        self._dirty = False

    def add(self, state: Tensor, action: Tensor, residual_delta: Tensor) -> None:
        s = state.detach().reshape(-1).to(dtype=torch.float32)
        a = action.detach().reshape(-1).to(dtype=torch.float32)
        r = residual_delta.detach().reshape(-1).to(dtype=torch.float32)
        if not (torch.all(torch.isfinite(s)) and torch.all(torch.isfinite(a)) and torch.all(torch.isfinite(r))):
            raise ValueError("ResidualDynamicsAdapter.add requires finite state, action, and residual_delta.")
        self._buffer.append((s, a, r))
        self._dirty = True

    def fit(self) -> bool:
        """Fit closed-form ridge residual model W = (X^T X + lambda I)^(-1) X^T Y."""
        if not self.is_ready:
            self._weights = None
            self._clip_min = None
            self._clip_max = None
            self._dirty = False
            return False

        states = torch.stack([item[0] for item in self._buffer], dim=0)
        actions = torch.stack([item[1] for item in self._buffer], dim=0)
        targets = torch.stack([item[2] for item in self._buffer], dim=0)
        ones = torch.ones((states.shape[0], 1), device=states.device, dtype=states.dtype)
        features = torch.cat([states, actions, ones], dim=-1)

        dim = features.shape[1]
        in_dim = self.state_dim + self.action_dim
        # Strongly damp underdetermined early buffers (< 2*(Ds+Da)) so MPPI cannot exploit linear extrapolation.
        effective_lambda = max(self.ridge_lambda, 10.0) if len(self._buffer) < 2 * in_dim else self.ridge_lambda
        reg = torch.full((dim,), effective_lambda, device=features.device, dtype=features.dtype)
        reg[-1] = min(effective_lambda, 1.0)
        gram = features.T @ features + torch.diag(reg)
        self._weights = torch.linalg.solve(gram, features.T @ targets)

        # Bound per-dimension predictions around observed buffer residuals to prevent rollout blowup.
        res_min = targets.min(dim=0).values
        res_max = targets.max(dim=0).values
        res_mean = targets.mean(dim=0)
        res_std = targets.std(dim=0, unbiased=False)
        max_dev = torch.maximum(res_max - res_mean, res_mean - res_min)
        half_bound = torch.clamp(torch.maximum(1.5 * max_dev, 3.5 * res_std), min=1e-3)
        self._clip_min = res_mean - half_bound
        self._clip_max = res_mean + half_bound
        self._dirty = False
        return True

    def predict_correction(self, state: Tensor, action: Tensor) -> Tensor:
        if self._dirty:
            self.fit()
        if self._weights is None:
            return torch.zeros_like(state)

        was_1d = state.ndim == 1
        s = state.unsqueeze(0) if was_1d else state
        a = action.unsqueeze(0) if action.ndim == 1 else action
        ones = torch.ones((s.shape[0], 1), device=s.device, dtype=s.dtype)
        features = torch.cat([s, a, ones], dim=-1)
        weights = self._weights.to(device=s.device, dtype=s.dtype)
        delta = features @ weights
        if self._clip_min is not None and self._clip_max is not None:
            clip_min = self._clip_min.to(device=delta.device, dtype=delta.dtype)
            clip_max = self._clip_max.to(device=delta.device, dtype=delta.dtype)
            delta = torch.clamp(delta, min=clip_min, max=clip_max)
        return delta.squeeze(0) if was_1d else delta


@torch.no_grad()
def compute_state_delta_residual(
    world_model: ValueEnsemble,
    state: Tensor,
    action: Tensor,
    next_state: Tensor,
) -> Tensor:
    """Compute (next_state - state) minus nominal detached state-delta prediction."""
    s = state.detach().reshape(-1)
    a = action.detach().reshape(-1)
    ns = next_state.detach().reshape(-1)
    if world_model.state_delta_anchor is not None:
        anchor_param = next(world_model.state_delta_anchor.parameters())
        s_in = s.to(device=anchor_param.device, dtype=anchor_param.dtype).unsqueeze(0)
        a_in = a.to(device=anchor_param.device, dtype=anchor_param.dtype).unsqueeze(0)
        nom_delta, _ = world_model.state_delta_anchor.predict_stats(s_in, a_in)
        nom_delta = nom_delta.squeeze(0).to(device=s.device, dtype=s.dtype)
    else:
        nom_delta = torch.zeros_like(s)
    return (ns - s) - nom_delta


@torch.no_grad()
def score_mppi_batch(
    world_model: ValueEnsemble,
    state: Tensor,
    actions: Tensor,
    desc_batch: Tensor,
    config: AgentConfig,
    *,
    residual_adapter: ResidualDynamicsAdapter | None = None,
    adapted: bool = False,
    beta_uncertainty: float | None = None,
) -> Tensor:
    """Score candidate MPPI action sequences [N, H, A] with K-head state-space dynamics uncertainty."""
    beta = config.mppi_beta_uncertainty if beta_uncertainty is None else float(beta_uncertainty)
    samples, horizon, _ = actions.shape
    if world_model.state_delta_anchor is not None:
        k = world_model.config.ensemble_size
        cur_s_k = state.view(1, 1, -1).expand(k, samples, -1).clone()
        head_returns = torch.zeros((k, samples), device=state.device, dtype=state.dtype)
        factor = 1.0
        for step in range(horizon):
            act_t = actions[:, step, :]
            act_k = act_t.unsqueeze(0).expand(k, -1, -1)
            # Encode each head's own diverging state trajectory so MPPI cannot exploit mean collapse.
            z_k = world_model.encode(cur_s_k, detach=True)
            head_returns = head_returns + factor * world_model.predict_rewards_k(z_k, act_k)
            deltas_k = world_model.state_delta_anchor.predict_deltas_per_head(cur_s_k, act_k)
            if adapted and residual_adapter is not None:
                corr = residual_adapter.predict_correction(
                    cur_s_k.reshape(-1, world_model.state_dim),
                    act_k.reshape(-1, world_model.action_dim),
                ).reshape(k, samples, world_model.state_dim)
                cur_s_k = cur_s_k + deltas_k + corr
            else:
                cur_s_k = cur_s_k + deltas_k
            factor *= config.gamma
        final_z_k = world_model.encode(cur_s_k, detach=True)
        desc_k = desc_batch.unsqueeze(0).expand(k, -1, -1)
        head_returns = head_returns + factor * world_model.predict_values_k(final_z_k, desc_k)
        mean_ret = head_returns.mean(dim=0)
        spread = head_returns.std(dim=0, unbiased=False)
        return mean_ret - beta * spread

    stats = world_model.rollout_return_stats(
        state.unsqueeze(0).expand(samples, -1), actions, desc_batch, gamma=config.gamma
    )
    return stats.mean_return - beta * stats.value_spread


@torch.no_grad()
def run_mppi_plan(
    world_model: ValueEnsemble,
    state: Tensor,
    descriptor: Tensor,
    config: AgentConfig,
    *,
    residual_adapter: ResidualDynamicsAdapter | None = None,
    adapt_residual: bool = False,
    beta_uncertainty: float | None = None,
    action_scale: float = 1.0,
    init_mean: Tensor | None = None,
) -> tuple[Tensor, bool]:
    """Run uncertainty-penalized MPPI with optional rolling ridge dynamics adaptation."""
    scale = float(action_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"action_scale must be finite and positive; got {action_scale}.")

    s = state.detach().reshape(-1)
    adapted = bool(residual_adapter.fit()) if (adapt_residual and residual_adapter is not None) else False
    horizon = config.mppi_horizon
    samples = config.mppi_samples
    act_dim = world_model.action_dim
    device, dtype = s.device, s.dtype

    if init_mean is not None and init_mean.shape == (horizon, act_dim):
        mean = init_mean.to(device=device, dtype=dtype).clone()
        std = torch.full((horizon, act_dim), 0.35 * scale, device=device, dtype=dtype)
    else:
        mean = torch.zeros((horizon, act_dim), device=device, dtype=dtype)
        std = torch.full((horizon, act_dim), 0.5 * scale, device=device, dtype=dtype)
    min_std = 0.05 * scale
    max_std = 1.0 * scale
    desc_batch = descriptor.to(device=device, dtype=dtype).reshape(-1).unsqueeze(0).expand(samples, -1)

    for _ in range(config.mppi_iterations):
        noise = torch.randn((samples, horizon, act_dim), device=device, dtype=dtype)
        actions = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * noise, -scale, scale)
        scores = score_mppi_batch(
            world_model=world_model,
            state=s,
            actions=actions,
            desc_batch=desc_batch,
            config=config,
            residual_adapter=residual_adapter,
            adapted=adapted,
            beta_uncertainty=beta_uncertainty,
        )
        safe_scores = torch.where(
            torch.isfinite(scores),
            scores,
            torch.full_like(scores, -1e9),
        )
        weights = torch.softmax((safe_scores - safe_scores.max()) / config.mppi_temperature, dim=0)
        mean = torch.einsum("n,nha->ha", weights, actions)
        var = torch.einsum("n,nha->ha", weights, (actions - mean.unsqueeze(0)) ** 2)
        std = torch.clamp(torch.sqrt(var + (1e-4 * scale * scale)), min_std, max_std)

    return mean[0], adapted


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
    w = config.online_window
    if len(window) < w:
        return None

    start_state = window[0][0].unsqueeze(0)
    actions = torch.stack([entry[1] for entry in window], dim=0).unsqueeze(0)
    desc = descriptor.to(device=start_state.device, dtype=start_state.dtype).reshape(1, -1)
    stats = world_model.rollout_return_stats(start_state, actions, desc, gamma=config.gamma)

    g_obs = 0.0
    discount = 1.0
    for _, _, reward in window:
        g_obs += discount * reward
        discount *= config.gamma

    cur_s = current_state.detach().reshape(-1).to(device=start_state.device, dtype=start_state.dtype)
    v_now = float(world_model.mean_value(cur_s.unsqueeze(0), desc).item())
    pred_return = float(stats.mean_return.item())
    td_residual = abs(pred_return - (g_obs + discount * v_now))

    val_np = stats.value_spread.detach().cpu().numpy()
    dyn_np = None if stats.state_delta_spread is None else stats.state_delta_spread.detach().cpu().numpy()
    raw_spread = calibrator.combine_spreads(w, val_np, dyn_np, uncertainty_source)
    threshold = float(calibrator.scale(w, np.array([pred_return]), raw_spread)[0])
    return td_residual, threshold


def select_ucb_index(
    q_values: NDArray[np.floating],
    uncertainty: NDArray[np.floating],
    ucb_counts: NDArray[np.float64],
    step: int,
    config: AgentConfig,
    tau_oos: float | None = None,
) -> tuple[int, float]:
    """Select archive niche via discounted UCB, preferring in-support options when tau_oos is set."""
    ucb_counts *= config.ucb_discount
    log_term = math.log(step + 2.0)
    ucb_scores = (
        q_values
        - config.ucb_beta_val * uncertainty
        + config.ucb_kappa * np.sqrt(log_term / (ucb_counts + 1.0))
    )
    if tau_oos is not None:
        in_support = np.flatnonzero(np.isfinite(uncertainty) & (uncertainty <= tau_oos))
        if in_support.size > 0:
            best_idx = int(in_support[int(np.argmax(ucb_scores[in_support]))])
        else:
            best_idx = int(np.argmax(ucb_scores))
    else:
        best_idx = int(np.argmax(ucb_scores))
    ucb_counts[best_idx] += 1.0
    return best_idx, float(np.min(uncertainty))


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
    ) -> None:
        if archive_descriptors.ndim != 2 or archive_descriptors.shape[0] == 0:
            raise ValueError("archive_descriptors must have shape [num_niches, desc_dim].")
        if uncertainty_source not in {"value", "state_delta", "max"}:
            raise ValueError("uncertainty_source must be 'value', 'state_delta', or 'max'.")

        self.actor = actor
        self.world_model = world_model
        self.calibrator = calibrator
        self.archive_descriptors = archive_descriptors.detach()
        self.config = config or AgentConfig()
        self.uncertainty_source = uncertainty_source

        self._allow_niche_switch = bool(self.config.allow_niche_switch)
        self._use_residual_adapter = bool(self.config.use_residual_adapter)

        self.residual_adapter = ResidualDynamicsAdapter(
            state_dim=world_model.state_dim,
            action_dim=world_model.action_dim,
            buffer_size=self.config.residual_buffer_size,
            min_steps=self.config.residual_min_steps,
            ridge_lambda=self.config.ridge_lambda,
        )
        self._window: deque[tuple[Tensor, Tensor, float]] = deque(maxlen=self.config.online_window)
        self._ucb_counts = np.zeros(archive_descriptors.shape[0], dtype=np.float64)
        self._active_niche = 0
        self._step = 0
        self._steps_since_check = 0
        self._violation_streak = 0
        self._in_alert = False

    def reset_episode(self, initial_niche: int = 0) -> None:
        if not 0 <= initial_niche < self.archive_descriptors.shape[0]:
            raise ValueError(
                f"initial_niche {initial_niche} out of range [0, {self.archive_descriptors.shape[0]})."
            )
        self._window.clear()
        self.residual_adapter.reset()
        self._ucb_counts.fill(0.0)
        self._active_niche = int(initial_niche)
        self._step = 0
        self._steps_since_check = 0
        self._violation_streak = 0
        self._in_alert = False

    def observe_transition(self, state: Tensor, action: Tensor, reward: float, next_state: Tensor) -> None:
        """Record one executed real transition into the TD window and ridge residual buffer."""
        s = state.detach().reshape(-1)
        a = action.detach().reshape(-1)
        ns = next_state.detach().reshape(-1)
        self._window.append((s, a, float(reward)))
        self._steps_since_check += 1

        residual = compute_state_delta_residual(self.world_model, s, a, ns)
        self.residual_adapter.add(s, a, residual)

    def _select_raw_spread(self, value_spread: Tensor, state_delta_spread: Tensor | None) -> np.ndarray:
        val_np = value_spread.detach().cpu().numpy()
        dyn_np = None if state_delta_spread is None else state_delta_spread.detach().cpu().numpy()
        return self.calibrator.combine_spreads(
            self.config.online_window, val_np, dyn_np, self.uncertainty_source
        )

    def _system1_action(self, state: Tensor, niche_idx: int) -> Tensor:
        desc = self.archive_descriptors[niche_idx].to(device=state.device, dtype=state.dtype)
        z = self.world_model.encode(state.unsqueeze(0), detach=True)
        return self.actor(z, desc.unsqueeze(0)).squeeze(0)

    @torch.no_grad()
    def compute_td_residual(self, current_state: Tensor) -> tuple[float, float] | None:
        """Return (r_t, calibrated_threshold) once w executed transitions are buffered."""
        return compute_window_td_residual(
            world_model=self.world_model,
            calibrator=self.calibrator,
            window=self._window,
            descriptor=self.archive_descriptors[self._active_niche],
            current_state=current_state,
            config=self.config,
            uncertainty_source=self.uncertainty_source,
        )

    @torch.no_grad()
    def select_niche_ucb(self, state: Tensor, tau_oos: float | None = None) -> tuple[int, float]:
        """Score all archive descriptors via w-step closed-loop rollouts of LatentActor."""
        w = self.config.online_window
        num_niches = self.archive_descriptors.shape[0]
        descs = self.archive_descriptors.to(device=state.device, dtype=state.dtype)
        cur_z = self.world_model.encode(state.unsqueeze(0), detach=True).expand(num_niches, -1)

        actions_list: list[Tensor] = []
        for _ in range(w):
            act = self.actor(cur_z, descs)
            actions_list.append(act)
            cur_z = self.world_model.step_canonical_latent(cur_z, act)

        actions = torch.stack(actions_list, dim=1)
        stats = self.world_model.rollout_return_stats(
            state.unsqueeze(0).expand(num_niches, -1), actions, descs, gamma=self.config.gamma
        )
        raw_spread = self._select_raw_spread(stats.value_spread, stats.state_delta_spread)
        q_np = stats.mean_return.cpu().numpy()
        u_cal = self.calibrator.scale(w, q_np, raw_spread)
        return select_ucb_index(q_np, u_cal, self._ucb_counts, self._step, self.config, tau_oos=tau_oos)

    @torch.no_grad()
    def plan_mppi(
        self,
        state: Tensor,
        descriptor: Tensor,
        adapt_residual: bool | None = None,
    ) -> tuple[Tensor, bool]:
        """Run uncertainty-penalized MPPI warm-started from System 1 with optional ridge adaptation."""
        use_adapter = self._use_residual_adapter if adapt_residual is None else bool(adapt_residual)
        desc_1 = descriptor.to(device=state.device, dtype=state.dtype).reshape(1, -1)
        cur_z = self.world_model.encode(state.reshape(1, -1), detach=True)
        warm_actions: list[Tensor] = []
        for _ in range(self.config.mppi_horizon):
            act = self.actor(cur_z, desc_1)
            warm_actions.append(act.squeeze(0))
            cur_z = self.world_model.step_canonical_latent(cur_z, act)
        init_mean = torch.stack(warm_actions, dim=0)
        return run_mppi_plan(
            world_model=self.world_model,
            state=state,
            descriptor=descriptor,
            config=self.config,
            residual_adapter=self.residual_adapter,
            adapt_residual=use_adapter,
            beta_uncertainty=self.config.mppi_beta_uncertainty,
            action_scale=self.actor.action_scale,
            init_mean=init_mean,
        )

    @torch.no_grad()
    def act(self, state: Tensor) -> tuple[Tensor, StepInfo]:
        """Select action via fast System 1, zero-search UCB niche switch, or RA-MPPI."""
        t0 = time.perf_counter()
        self._step += 1
        s = state.detach().reshape(-1)
        device, dtype = s.device, s.dtype
        w = self.config.online_window
        should_check = len(self._window) >= w and (self._steps_since_check >= w or self._in_alert)
        residual_check = self.compute_td_residual(s) if should_check else None
        if residual_check is not None:
            self._steps_since_check = 0

        if residual_check is None or residual_check[0] <= residual_check[1]:
            if residual_check is not None:
                self._in_alert = False
                self._violation_streak = 0
            action = self._system1_action(s, self._active_niche)
            td_res, thresh = residual_check if residual_check is not None else (None, None)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system1", self._active_niche, td_res, thresh, None, False, elapsed_ms)

        td_res, thresh = residual_check
        self._violation_streak += 1
        if not self._in_alert and self._violation_streak < self.config.confirm_windows:
            action = self._system1_action(s, self._active_niche)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system1", self._active_niche, td_res, thresh, None, False, elapsed_ms)

        if not self._allow_niche_switch:
            self._in_alert = True
            desc = self.archive_descriptors[self._active_niche].to(device=device, dtype=dtype)
            action, adapted = self.plan_mppi(s, desc)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system2_ra_mppi", self._active_niche, td_res, thresh, None, adapted, elapsed_ms)

        tau_oos = self.config.tau_oos_multiplier * self.calibrator.u_max(w)
        best_niche, min_u_cal = self.select_niche_ucb(s, tau_oos=tau_oos)

        if min_u_cal <= tau_oos:
            self._active_niche = best_niche
            # Flush pre-switch transitions so the newly selected niche is judged on its own clean w-step window.
            self._window.clear()
            self._steps_since_check = 0
            self._violation_streak = 0
            self._in_alert = False
            action = self._system1_action(s, self._active_niche)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("niche_switch", self._active_niche, td_res, thresh, min_u_cal, False, elapsed_ms)

        self._in_alert = True
        desc = self.archive_descriptors[best_niche].to(device=device, dtype=dtype)
        action, adapted = self.plan_mppi(s, desc)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return action, StepInfo("system2_ra_mppi", best_niche, td_res, thresh, min_u_cal, adapted, elapsed_ms)
