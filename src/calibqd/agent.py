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


def _world_model_device_dtype(world_model: ValueEnsemble) -> tuple[torch.device, torch.dtype]:
    wm_param = next(world_model.parameters(), None)
    if wm_param is not None:
        return wm_param.device, wm_param.dtype
    wm_buf = next(world_model.buffers(), None)
    if wm_buf is not None:
        return wm_buf.device, wm_buf.dtype
    return torch.device("cpu"), torch.float32


def _align_flat_tensor(
    tensor: Tensor,
    expected_dim: int,
    name: str,
    device: torch.device,
    dtype: torch.dtype,
    *,
    require_finite: bool = False,
) -> Tensor:
    flat = tensor.detach().reshape(-1)
    if flat.numel() != expected_dim:
        raise ValueError(f"{name} must have {expected_dim} elements; got {flat.numel()}.")
    if require_finite and not torch.all(torch.isfinite(flat)):
        raise ValueError(f"{name} must contain only finite values.")
    return flat.to(device=device, dtype=dtype)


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
        self._affine_buffer: deque[tuple[Tensor, Tensor]] = deque(maxlen=buffer_size)
        self._weights: Tensor | None = None
        self._clip_min: Tensor | None = None
        self._clip_max: Tensor | None = None
        self._affine_gain: Tensor | None = None
        self._affine_bias: Tensor | None = None
        self._dirty = False

    def __len__(self) -> int:
        return len(self._buffer)

    @property
    def is_ready(self) -> bool:
        return len(self._buffer) >= self.min_steps

    def reset(self) -> None:
        self._buffer.clear()
        self._affine_buffer.clear()
        self._weights = None
        self._clip_min = None
        self._clip_max = None
        self._affine_gain = None
        self._affine_bias = None
        self._dirty = False

    def add(
        self,
        state: Tensor,
        action: Tensor,
        residual_delta: Tensor,
        nom_delta: Tensor | None = None,
    ) -> None:
        if state.numel() != self.state_dim:
            raise ValueError(f"state must have {self.state_dim} elements; got {state.numel()}.")
        if action.numel() != self.action_dim:
            raise ValueError(f"action must have {self.action_dim} elements; got {action.numel()}.")
        if residual_delta.numel() != self.state_dim:
            raise ValueError(
                f"residual_delta must have {self.state_dim} elements; got {residual_delta.numel()}."
            )
        s = state.detach().reshape(-1).to(dtype=torch.float32)
        a = action.detach().reshape(-1).to(dtype=torch.float32)
        r = residual_delta.detach().reshape(-1).to(dtype=torch.float32)
        if not (torch.all(torch.isfinite(s)) and torch.all(torch.isfinite(a)) and torch.all(torch.isfinite(r))):
            raise ValueError("ResidualDynamicsAdapter.add requires finite state, action, and residual_delta.")
        if nom_delta is not None:
            if nom_delta.numel() != self.state_dim:
                raise ValueError(f"nom_delta must have {self.state_dim} elements; got {nom_delta.numel()}.")
            nd = nom_delta.detach().reshape(-1).to(dtype=torch.float32)
            if not torch.all(torch.isfinite(nd)):
                raise ValueError("ResidualDynamicsAdapter.add requires finite nom_delta.")
            self._affine_buffer.append((nd, r + nd))
        else:
            self._affine_buffer.clear()
        self._buffer.append((s, a, r))
        self._dirty = True

    def fit(self) -> bool:
        """Fit diagonal affine dynamics scaling when nominal deltas are buffered, else ridge residual."""
        if not self.is_ready:
            self._weights = None
            self._clip_min = None
            self._clip_max = None
            self._affine_gain = None
            self._affine_bias = None
            self._dirty = False
            return False

        if len(self._affine_buffer) == len(self._buffer):
            target_device = self._affine_buffer[0][0].device
            if all(
                item[0].device == target_device and item[1].device == target_device
                for item in self._affine_buffer
            ):
                dn = torch.stack([item[0] for item in self._affine_buffer], dim=0)
                da = torch.stack([item[1] for item in self._affine_buffer], dim=0)
            else:
                dn = torch.stack([item[0].to(device=target_device) for item in self._affine_buffer], dim=0)
                da = torch.stack([item[1].to(device=target_device) for item in self._affine_buffer], dim=0)
            dn_mean = dn.mean(dim=0, keepdim=True)
            da_mean = da.mean(dim=0, keepdim=True)
            damp = max(float(self.ridge_lambda), 1.0)
            cov = ((dn - dn_mean) * (da - da_mean)).sum(dim=0)
            var = ((dn - dn_mean) ** 2).sum(dim=0)
            g = torch.clamp((cov + damp) / (var + damp), 0.2, 1.5)
            b = (da - g.unsqueeze(0) * dn).mean(dim=0)
            self._affine_gain = g
            self._affine_bias = b
            self._weights = None
            self._clip_min = None
            self._clip_max = None
            self._dirty = False
            return True

        self._affine_gain = None
        self._affine_bias = None
        target_device = self._buffer[0][0].device
        if all(
            item[0].device == target_device
            and item[1].device == target_device
            and item[2].device == target_device
            for item in self._buffer
        ):
            states = torch.stack([item[0] for item in self._buffer], dim=0)
            actions = torch.stack([item[1] for item in self._buffer], dim=0)
            targets = torch.stack([item[2] for item in self._buffer], dim=0)
        else:
            states = torch.stack([item[0].to(device=target_device) for item in self._buffer], dim=0)
            actions = torch.stack([item[1].to(device=target_device) for item in self._buffer], dim=0)
            targets = torch.stack([item[2].to(device=target_device) for item in self._buffer], dim=0)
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
        if self._weights is None:
            return torch.zeros_like(state)

        ones = torch.ones((*state.shape[:-1], 1), device=state.device, dtype=state.dtype)
        features = torch.cat([state, action, ones], dim=-1)
        weights = self._weights.to(device=state.device, dtype=state.dtype)
        delta = features @ weights
        if self._clip_min is not None and self._clip_max is not None:
            clip_min = self._clip_min.to(device=delta.device, dtype=delta.dtype)
            clip_max = self._clip_max.to(device=delta.device, dtype=delta.dtype)
            delta = torch.clamp(delta, min=clip_min, max=clip_max)
        return delta

    def apply_dynamics_correction(self, deltas: Tensor, state: Tensor, action: Tensor) -> Tensor:
        if self._dirty:
            self.fit()
        if self._affine_gain is not None and self._affine_bias is not None:
            g = self._affine_gain.to(device=deltas.device, dtype=deltas.dtype)
            b = self._affine_bias.to(device=deltas.device, dtype=deltas.dtype)
            return g * deltas + b
        return deltas + self.predict_correction(state, action)


@torch.no_grad()
def compute_state_delta_residual_and_nominal(
    world_model: ValueEnsemble,
    state: Tensor,
    action: Tensor,
    next_state: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute ((next_state - state) - nom_delta, nom_delta) in a single anchor pass."""
    wm_device, wm_dtype = _world_model_device_dtype(world_model)
    s = _align_flat_tensor(state, world_model.state_dim, "state", wm_device, wm_dtype)
    a = _align_flat_tensor(action, world_model.action_dim, "action", wm_device, wm_dtype)
    ns = _align_flat_tensor(next_state, world_model.state_dim, "next_state", wm_device, wm_dtype)
    if world_model.state_delta_anchor is not None:
        anchor_param = next(world_model.state_delta_anchor.parameters())
        s_in = s.to(device=anchor_param.device, dtype=anchor_param.dtype).unsqueeze(0)
        a_in = a.to(device=anchor_param.device, dtype=anchor_param.dtype).unsqueeze(0)
        nom_delta, _ = world_model.state_delta_anchor.predict_stats(s_in, a_in)
        nom_delta = nom_delta.squeeze(0).to(device=wm_device, dtype=wm_dtype)
    else:
        nom_delta = torch.zeros_like(s)
    return (ns - s) - nom_delta, nom_delta


@torch.no_grad()
def compute_state_delta_residual(
    world_model: ValueEnsemble,
    state: Tensor,
    action: Tensor,
    next_state: Tensor,
) -> Tensor:
    """Compute (next_state - state) minus nominal detached state-delta prediction."""
    residual, _ = compute_state_delta_residual_and_nominal(world_model, state, action, next_state)
    return residual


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
    wm_device, wm_dtype = _world_model_device_dtype(world_model)
    s = _align_flat_tensor(state, world_model.state_dim, "state", wm_device, wm_dtype)
    if actions.ndim != 3 or actions.shape[0] < 1 or actions.shape[1] < 1 or actions.shape[2] != world_model.action_dim:
        raise ValueError(
            f"actions must have shape [N>=1, H>=1, {world_model.action_dim}]; got {tuple(actions.shape)}."
        )
    samples, horizon, _ = actions.shape
    if desc_batch.ndim != 2 or desc_batch.shape != (samples, world_model.desc_dim):
        raise ValueError(
            f"desc_batch must have shape [{samples}, {world_model.desc_dim}]; got {tuple(desc_batch.shape)}."
        )
    actions_aligned = actions.to(device=wm_device, dtype=wm_dtype)
    desc_aligned = desc_batch.to(device=wm_device, dtype=wm_dtype)

    beta = config.mppi_beta_uncertainty if beta_uncertainty is None else float(beta_uncertainty)
    if world_model.state_delta_anchor is not None:
        k = world_model.config.ensemble_size
        cur_s_k = s.view(1, 1, -1).expand(k, samples, -1).clone()
        head_returns = torch.zeros((k, samples), device=wm_device, dtype=wm_dtype)
        factor = 1.0
        for step in range(horizon):
            act_t = actions_aligned[:, step, :]
            act_k = act_t.unsqueeze(0).expand(k, -1, -1)
            # Encode each head's own diverging state trajectory so MPPI cannot exploit mean collapse.
            z_k = world_model.encode(cur_s_k, detach=True)
            head_returns = head_returns + factor * world_model.predict_rewards_k(z_k, act_k)
            deltas_k = world_model.state_delta_anchor.predict_deltas_per_head(cur_s_k, act_k)
            if adapted and residual_adapter is not None:
                cur_s_k = cur_s_k + residual_adapter.apply_dynamics_correction(deltas_k, cur_s_k, act_k)
            else:
                cur_s_k = cur_s_k + deltas_k
            factor *= config.gamma
        final_z_k = world_model.encode(cur_s_k, detach=True)
        desc_k = desc_aligned.unsqueeze(0).expand(k, -1, -1)
        head_returns = head_returns + factor * world_model.predict_values_k(final_z_k, desc_k)
        mean_ret = head_returns.mean(dim=0)
        spread = head_returns.std(dim=0, unbiased=False)
        return mean_ret - beta * spread

    stats = world_model.rollout_return_stats(
        s.unsqueeze(0).expand(samples, -1), actions_aligned, desc_aligned, gamma=config.gamma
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

    device, dtype = _world_model_device_dtype(world_model)
    s = _align_flat_tensor(state, world_model.state_dim, "state", device, dtype)
    d = _align_flat_tensor(descriptor, world_model.desc_dim, "descriptor", device, dtype)
    adapted = bool(residual_adapter.fit()) if (adapt_residual and residual_adapter is not None) else False
    horizon = config.mppi_horizon
    samples = config.mppi_samples
    act_dim = world_model.action_dim

    if init_mean is not None and init_mean.shape == (horizon, act_dim):
        mean = init_mean.to(device=device, dtype=dtype).clone()
        std = torch.full((horizon, act_dim), 0.35 * scale, device=device, dtype=dtype)
    else:
        mean = torch.zeros((horizon, act_dim), device=device, dtype=dtype)
        std = torch.full((horizon, act_dim), 0.5 * scale, device=device, dtype=dtype)
    min_std = 0.05 * scale
    max_std = 1.0 * scale
    desc_batch = d.unsqueeze(0).expand(samples, -1)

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
        temp = config.mppi_temperature * max(float(safe_scores.std(unbiased=False).item()), 1.0)
        weights = torch.softmax((safe_scores - safe_scores.max()) / temp, dim=0)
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
    stats = world_model.rollout_return_stats(start_state, actions, desc, gamma=config.gamma)

    g_obs = 0.0
    discount = 1.0
    for _, _, reward in window:
        g_obs += discount * reward
        discount *= config.gamma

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
    exclude_niche: int | None = None,
) -> tuple[int, float]:
    """Select archive niche via discounted UCB, preferring in-support options when tau_oos is set."""
    q_arr = np.asarray(q_values, dtype=np.float64)
    u_arr = np.asarray(uncertainty, dtype=np.float64)
    if exclude_niche is not None and not (0 <= exclude_niche < u_arr.size):
        raise ValueError(f"exclude_niche {exclude_niche} out of range [0, {u_arr.size}).")
    ucb_counts *= config.ucb_discount
    log_term = math.log(step + 2.0)
    penalty = np.where(np.isnan(u_arr), np.nan, 0.0) if config.ucb_beta_val == 0.0 else config.ucb_beta_val * u_arr
    ucb_scores = (
        q_arr
        - penalty
        + config.ucb_kappa * np.sqrt(log_term / (ucb_counts + 1.0))
    )
    safe_scores = np.where(np.isnan(ucb_scores), -np.inf, ucb_scores)
    valid_mask = np.ones(u_arr.size, dtype=bool)
    if exclude_niche is not None and u_arr.size > 1:
        valid_mask[exclude_niche] = False
        safe_scores = np.where(valid_mask, safe_scores, -np.inf)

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
    ucb_counts[best_idx] += 1.0
    return best_idx, float(np.min(u_arr[valid_mask]))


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
        if uncertainty_source not in {"value", "state_delta", "max"}:
            raise ValueError("uncertainty_source must be 'value', 'state_delta', or 'max'.")
        if uncertainty_source in {"state_delta", "max"} and world_model.state_delta_anchor is None:
            raise ValueError(
                f"uncertainty_source={uncertainty_source!r} requires world_model.state_delta_anchor to be enabled."
            )

        self.actor = actor
        self.world_model = world_model
        self.calibrator = calibrator
        self.archive_descriptors = archive_descriptors.detach()
        self.config = config or AgentConfig()
        self.uncertainty_source = uncertainty_source
        self.nominal_niche = int(nominal_niche)
        self.use_base_on_nominal = bool(use_base_on_nominal)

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
        self._dyn_rmse_window: deque[float] = deque(maxlen=self.config.online_window)
        self._ucb_counts = np.zeros(archive_descriptors.shape[0], dtype=np.float64)
        self._active_niche = self.nominal_niche
        self._step = 0
        self._steps_since_check = 0
        self._violation_streak = 0
        self._in_alert = False
        self._switched_from_nominal = False

    def reset_episode(self, initial_niche: int | None = None) -> None:
        niche = self.nominal_niche if initial_niche is None else int(initial_niche)
        if not 0 <= niche < self.archive_descriptors.shape[0]:
            raise ValueError(
                f"initial_niche {niche} out of range [0, {self.archive_descriptors.shape[0]})."
            )
        self._window.clear()
        self._dyn_rmse_window.clear()
        self.residual_adapter.reset()
        self._ucb_counts.fill(0.0)
        self._active_niche = niche
        self._step = 0
        self._steps_since_check = 0
        self._violation_streak = 0
        self._in_alert = False
        self._switched_from_nominal = False

    def observe_transition(self, state: Tensor, action: Tensor, reward: float, next_state: Tensor) -> None:
        """Record one executed real transition into the TD window and ridge residual buffer."""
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

        residual, nom_delta = compute_state_delta_residual_and_nominal(self.world_model, s, a, ns)
        anchor = self.world_model.state_delta_anchor
        self.residual_adapter.add(s, a, residual, nom_delta=nom_delta if anchor is not None else None)
        if anchor is not None:
            delta_std = anchor.delta_std.to(device=residual.device, dtype=residual.dtype)
            step_rmse = float(((residual / delta_std) ** 2).mean().sqrt().item())
            self._dyn_rmse_window.append(step_rmse)

    def _select_raw_spread(self, value_spread: Tensor, state_delta_spread: Tensor | None) -> np.ndarray:
        val_np = value_spread.detach().cpu().numpy()
        dyn_np = None if state_delta_spread is None else state_delta_spread.detach().cpu().numpy()
        return self.calibrator.combine_spreads(
            self.config.online_window, val_np, dyn_np, self.uncertainty_source
        )

    def _call_actor(self, z: Tensor, desc: Tensor) -> Tensor:
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        actor_param = next(self.actor.parameters(), None)
        if actor_param is not None:
            a_device, a_dtype = actor_param.device, actor_param.dtype
            act = self.actor(z.to(device=a_device, dtype=a_dtype), desc.to(device=a_device, dtype=a_dtype))
        else:
            act = self.actor(z, desc)
        return act.to(device=wm_device, dtype=wm_dtype)

    def _call_base_policy(self, z: Tensor) -> Tensor:
        if self.actor.base_policy is None:
            raise RuntimeError("actor.base_policy is None; cannot compute base policy action.")
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        bp_ref = next(self.actor.base_policy.parameters(), None)
        if bp_ref is None:
            bp_ref = next(self.actor.base_policy.buffers(), None)
        with torch.no_grad():
            if bp_ref is not None:
                act = self.actor.base_policy(z.to(device=bp_ref.device, dtype=bp_ref.dtype))
            else:
                act = self.actor.base_policy(z)
        act = torch.clamp(act, -self.actor.action_scale, self.actor.action_scale)
        return act.to(device=wm_device, dtype=wm_dtype)

    def _system1_action(self, state: Tensor, niche_idx: int) -> Tensor:
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype)
        z = self.world_model.encode(s.unsqueeze(0), detach=True)
        if self.use_base_on_nominal and self.actor.base_policy is not None and niche_idx == self.nominal_niche:
            return self._call_base_policy(z).squeeze(0)
        desc = self.archive_descriptors[niche_idx].to(device=wm_device, dtype=wm_dtype)
        return self._call_actor(z, desc.unsqueeze(0)).squeeze(0)

    @torch.no_grad()
    def compute_td_residual(self, current_state: Tensor) -> tuple[float, float] | None:
        """Return (r_t, calibrated_threshold) once w executed transitions are buffered."""
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        cur_s = _align_flat_tensor(
            current_state, self.world_model.state_dim, "current_state", wm_device, wm_dtype
        )
        result = compute_window_td_residual(
            world_model=self.world_model,
            calibrator=self.calibrator,
            window=self._window,
            descriptor=self.archive_descriptors[self._active_niche],
            current_state=cur_s,
            config=self.config,
            uncertainty_source=self.uncertainty_source,
        )
        if result is None:
            return None
        td_residual, threshold = result
        w = self.config.online_window
        table = self.calibrator.get_table(w)
        if table.dyn_rmse_threshold is not None and len(self._dyn_rmse_window) == w:
            mean_dyn_rmse = sum(self._dyn_rmse_window) / len(self._dyn_rmse_window)
            if mean_dyn_rmse > table.dyn_rmse_threshold:
                td_residual = max(td_residual, threshold * (mean_dyn_rmse / table.dyn_rmse_threshold))
        return td_residual, threshold

    @torch.no_grad()
    def select_niche_ucb(
        self,
        state: Tensor,
        tau_oos: float | None = None,
        exclude_niche: int | None = None,
    ) -> tuple[int, float]:
        """Score all archive descriptors via w-step closed-loop rollouts of LatentActor."""
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype)
        w = self.config.online_window
        num_niches = self.archive_descriptors.shape[0]
        descs = self.archive_descriptors.to(device=wm_device, dtype=wm_dtype)
        cur_z = self.world_model.encode(s.unsqueeze(0), detach=True).expand(num_niches, -1)

        actions_list: list[Tensor] = []
        use_base_nominal = self.use_base_on_nominal and self.actor.base_policy is not None
        for _ in range(w):
            act = self._call_actor(cur_z, descs)
            if use_base_nominal:
                base_act = self._call_base_policy(cur_z[self.nominal_niche : self.nominal_niche + 1])
                act = act.clone()
                act[self.nominal_niche] = base_act.squeeze(0)
            actions_list.append(act)
            cur_z = self.world_model.step_canonical_latent(cur_z, act)

        actions = torch.stack(actions_list, dim=1)
        stats = self.world_model.rollout_return_stats(
            s.unsqueeze(0).expand(num_niches, -1), actions, descs, gamma=self.config.gamma
        )
        raw_spread = self._select_raw_spread(stats.value_spread, stats.state_delta_spread)
        q_np = stats.mean_return.detach().cpu().numpy()
        u_cal = self.calibrator.scale(w, q_np, raw_spread)
        return select_ucb_index(
            q_np,
            u_cal,
            self._ucb_counts,
            self._step,
            self.config,
            tau_oos=tau_oos,
            exclude_niche=exclude_niche,
        )

    @torch.no_grad()
    def plan_mppi(
        self,
        state: Tensor,
        descriptor: Tensor,
        adapt_residual: bool | None = None,
        use_base_warmstart: bool | None = None,
    ) -> tuple[Tensor, bool]:
        """Run uncertainty-penalized MPPI warm-started from System 1 with optional ridge adaptation."""
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype)
        desc = _align_flat_tensor(descriptor, self.world_model.desc_dim, "descriptor", wm_device, wm_dtype)
        use_adapter = self._use_residual_adapter if adapt_residual is None else bool(adapt_residual)
        if use_base_warmstart is None:
            nom_desc = self.archive_descriptors[self.nominal_niche].to(device=desc.device, dtype=desc.dtype)
            use_base = bool(
                self.use_base_on_nominal
                and self.actor.base_policy is not None
                and torch.allclose(desc, nom_desc, atol=1e-6)
            )
        else:
            use_base = bool(
                use_base_warmstart and self.use_base_on_nominal and self.actor.base_policy is not None
            )
        desc_1 = desc.reshape(1, -1)
        cur_z = self.world_model.encode(s.reshape(1, -1), detach=True)
        warm_actions: list[Tensor] = []
        for _ in range(self.config.mppi_horizon):
            act = self._call_base_policy(cur_z) if use_base else self._call_actor(cur_z, desc_1)
            warm_actions.append(act.squeeze(0))
            cur_z = self.world_model.step_canonical_latent(cur_z, act)
        init_mean = torch.stack(warm_actions, dim=0)
        return run_mppi_plan(
            world_model=self.world_model,
            state=s,
            descriptor=desc,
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
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype, require_finite=True)
        self._step += 1
        device, dtype = wm_device, wm_dtype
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

        if not self._allow_niche_switch or self._switched_from_nominal:
            self._in_alert = True
            desc = self.archive_descriptors[self._active_niche].to(device=device, dtype=dtype)
            action, adapted = self.plan_mppi(
                s,
                desc,
                use_base_warmstart=(self._active_niche == self.nominal_niche),
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system2_ra_mppi", self._active_niche, td_res, thresh, None, adapted, elapsed_ms)

        tau_oos = self.config.tau_oos_multiplier * self.calibrator.u_max(w)
        exclude_niche = self._active_niche if self.archive_descriptors.shape[0] > 1 else None
        best_niche, min_u_cal = self.select_niche_ucb(s, tau_oos=tau_oos, exclude_niche=exclude_niche)

        if min_u_cal <= tau_oos:
            self._active_niche = best_niche
            self._switched_from_nominal = True
            # Flush pre-switch transitions so the newly selected niche is judged on its own clean w-step window.
            self._window.clear()
            self._dyn_rmse_window.clear()
            self._steps_since_check = 0
            self._violation_streak = 0
            self._in_alert = False
            action = self._system1_action(s, self._active_niche)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("niche_switch", self._active_niche, td_res, thresh, min_u_cal, False, elapsed_ms)

        self._in_alert = True
        desc = self.archive_descriptors[best_niche].to(device=device, dtype=dtype)
        action, adapted = self.plan_mppi(
            s,
            desc,
            use_base_warmstart=(best_niche == self.nominal_niche),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return action, StepInfo("system2_ra_mppi", best_niche, td_res, thresh, min_u_cal, adapted, elapsed_ms)
