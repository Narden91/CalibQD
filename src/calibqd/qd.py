"""Uncertainty-penalized CMA-MAE built on pyribs with zero MuJoCo dependency."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import ArrayLike, NDArray
from ribs.archives import GridArchive
from ribs.emitters import EvolutionStrategyEmitter
from ribs.schedulers import Scheduler
from torch import Tensor

from calibqd.config import QDConfig
from calibqd.conformal import MondrianEnsembleCalibrator
from calibqd.world_model import ValueEnsemble, cuda_graph_capture_guard

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class PolicySpec:
    """Layout of a compact 2-layer tanh (or residual) policy (latent_dim -> hidden_dim -> action_dim)."""

    latent_dim: int
    hidden_dim: int
    action_dim: int
    action_scale: float = 1.0
    residual_scale: float = 0.5

    def __post_init__(self) -> None:
        if self.latent_dim < 1 or self.hidden_dim < 1 or self.action_dim < 1:
            raise ValueError("PolicySpec dimensions must all be >= 1.")
        if (
            not math.isfinite(self.action_scale)
            or self.action_scale <= 0.0
            or not math.isfinite(self.residual_scale)
            or self.residual_scale <= 0.0
        ):
            raise ValueError("action_scale and residual_scale must be finite and positive.")

    @property
    def param_dim(self) -> int:
        return (
            self.latent_dim * self.hidden_dim
            + self.hidden_dim
            + self.hidden_dim * self.action_dim
            + self.action_dim
        )


def _unpack_policy_params(
    params: Tensor,
    spec: PolicySpec,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    p_count = params.shape[0]
    d_z, d_h, d_a = spec.latent_dim, spec.hidden_dim, spec.action_dim
    w1_end = d_z * d_h
    b1_end = w1_end + d_h
    w2_end = b1_end + d_h * d_a
    w1 = params[:, :w1_end].reshape(p_count, d_z, d_h)
    b1 = params[:, w1_end:b1_end].unsqueeze(1)
    w2 = params[:, b1_end:w2_end].reshape(p_count, d_h, d_a)
    b2 = params[:, w2_end:].unsqueeze(1)
    return w1, b1, w2, b2


def _resolve_base_policy_meta(
    base_policy: nn.Module | None,
) -> tuple[torch.device | None, torch.dtype | None, bool]:
    if base_policy is None:
        return None, None, False
    bp_param = next(base_policy.parameters(), None)
    if bp_param is None:
        bp_param = next(base_policy.buffers(), None)
    bp_dev = None if bp_param is None else bp_param.device
    bp_dt = None if bp_param is None else bp_param.dtype
    uses_raw = bool(getattr(base_policy, "uses_raw_state", False))
    return bp_dev, bp_dt, uses_raw


def _eval_unpacked_policy_actions(
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
    z: Tensor,
    spec: PolicySpec,
    base_policy: nn.Module | None,
    bp_dev: torch.device | None,
    bp_dt: torch.dtype | None,
    uses_raw_state: bool,
    states: Tensor | None,
) -> Tensor:
    p_count, b_count, d_z = z.shape
    d_a = spec.action_dim
    hidden = torch.tanh(torch.bmm(z, w1) + b1)
    delta = torch.tanh(torch.bmm(hidden, w2) + b2)
    if base_policy is not None:
        z_flat = z.reshape(-1, d_z)
        z_arg = (
            z_flat.to(device=bp_dev, dtype=bp_dt)
            if bp_dev is not None and (bp_dev != z.device or bp_dt != z.dtype)
            else z_flat
        )
        if states is not None and uses_raw_state:
            s_flat = states.reshape(-1, states.shape[-1])
            s_arg = (
                s_flat.to(device=bp_dev, dtype=bp_dt)
                if bp_dev is not None and (bp_dev != s_flat.device or bp_dt != s_flat.dtype)
                else s_flat
            )
            base_act = base_policy(z_arg, state=s_arg)
        else:
            base_act = base_policy(z_arg)
        if base_act.device != z.device or base_act.dtype != z.dtype:
            base_act = base_act.to(device=z.device, dtype=z.dtype)
        base_act = base_act.reshape(p_count, b_count, d_a)
        return torch.clamp(
            base_act + delta * (spec.residual_scale * spec.action_scale),
            -spec.action_scale,
            spec.action_scale,
        )
    return delta * spec.action_scale


def batched_policy_actions(
    params: Tensor,
    latents: Tensor,
    spec: PolicySpec,
    base_policy: nn.Module | None = None,
    states: Tensor | None = None,
) -> Tensor:
    """Evaluate P candidate 2-layer tanh (or BC-residual) policies on [P, B, D_z] or [P, D_z] latents."""
    if params.ndim != 2 or params.shape[1] != spec.param_dim:
        raise ValueError(
            f"params must have shape [P, {spec.param_dim}]; got {tuple(params.shape)}"
        )
    p_count = params.shape[0]
    squeeze_batch = False
    if latents.ndim == 2:
        if latents.shape != (p_count, spec.latent_dim):
            raise ValueError(
                f"2D latents must have shape [{p_count}, {spec.latent_dim}]; got {tuple(latents.shape)}"
            )
        z = latents.unsqueeze(1)
        squeeze_batch = True
    elif latents.ndim == 3:
        if latents.shape[0] != p_count or latents.shape[2] != spec.latent_dim:
            raise ValueError(
                f"3D latents must have shape [{p_count}, B, {spec.latent_dim}]; got {tuple(latents.shape)}"
            )
        z = latents
    else:
        raise ValueError(f"latents must be 2D or 3D; got shape {tuple(latents.shape)}")

    s_flat: Tensor | None = None
    if states is not None:
        if squeeze_batch:
            if states.ndim != 2 or states.shape[0] != p_count:
                raise ValueError(
                    f"2D states must have leading dim {p_count}; got {tuple(states.shape)}"
                )
            s_flat = states.unsqueeze(1).reshape(-1, states.shape[-1])
        else:
            if states.ndim != 3 or states.shape[:2] != (p_count, z.shape[1]):
                raise ValueError(
                    f"3D states must have leading shape {(p_count, z.shape[1])}; got {tuple(states.shape)}"
                )
            s_flat = states.reshape(-1, states.shape[-1])

    p_tensor = params.to(device=z.device, dtype=z.dtype)
    d_z, d_h, d_a = spec.latent_dim, spec.hidden_dim, spec.action_dim
    w1_end = d_z * d_h
    b1_end = w1_end + d_h
    w2_end = b1_end + d_h * d_a

    w1 = p_tensor[:, :w1_end].reshape(p_count, d_z, d_h)
    b1 = p_tensor[:, w1_end:b1_end].unsqueeze(1)
    w2 = p_tensor[:, b1_end:w2_end].reshape(p_count, d_h, d_a)
    b2 = p_tensor[:, w2_end:].unsqueeze(1)

    hidden = torch.tanh(torch.bmm(z, w1) + b1)
    delta = torch.tanh(torch.bmm(hidden, w2) + b2)
    if base_policy is not None:
        bp_param = next(base_policy.parameters(), None)
        if bp_param is None:
            bp_param = next(base_policy.buffers(), None)
        z_flat = z.reshape(-1, d_z)
        z_arg = (
            z_flat.to(device=bp_param.device, dtype=bp_param.dtype)
            if bp_param is not None and (bp_param.device != z.device or bp_param.dtype != z.dtype)
            else z_flat
        )
        if s_flat is not None and getattr(base_policy, "uses_raw_state", False):
            s_arg = (
                s_flat.to(device=bp_param.device, dtype=bp_param.dtype)
                if bp_param is not None and (bp_param.device != s_flat.device or bp_param.dtype != s_flat.dtype)
                else s_flat
            )
            base_act = base_policy(z_arg, state=s_arg).to(device=z.device, dtype=z.dtype)
        else:
            base_act = base_policy(z_arg).to(device=z.device, dtype=z.dtype)
        base_act = base_act.reshape(p_count, z.shape[1], d_a)
        actions = torch.clamp(
            base_act + delta * (spec.residual_scale * spec.action_scale),
            -spec.action_scale,
            spec.action_scale,
        )
    else:
        actions = delta * spec.action_scale
    return actions.squeeze(1) if squeeze_batch else actions


def single_policy_action(
    param: Tensor,
    latent: Tensor,
    spec: PolicySpec,
    base_policy: nn.Module | None = None,
    state: Tensor | None = None,
) -> Tensor:
    """Evaluate one flattened policy parameter vector on [D_z] or [B, D_z] latents."""
    if param.numel() != spec.param_dim:
        raise ValueError(f"param must have {spec.param_dim} elements; got {param.numel()}")
    if latent.ndim not in (1, 2) or latent.shape[-1] != spec.latent_dim:
        raise ValueError(
            f"latent must have shape [{spec.latent_dim}] or [B, {spec.latent_dim}]; "
            f"got {tuple(latent.shape)}"
        )
    p = param.reshape(1, spec.param_dim)
    states_arg = None if state is None else state.unsqueeze(0)
    return batched_policy_actions(
        p, latent.unsqueeze(0), spec, base_policy=base_policy, states=states_arg
    ).squeeze(0)


@dataclass(frozen=True)
class TellSummary:
    total_candidates: int
    admitted_candidates: int
    rejected_by_umax: int
    archive_coverage: float
    qd_score: float


def score_lcb(
    mean_returns: ArrayLike,
    cal_return_uncertainty: ArrayLike,
    desc_spread: ArrayLike,
    beta_val: float,
    beta_desc: float,
) -> FloatArray:
    """Compute F_LCB = J_hat - beta_val * u_cal^(H) - beta_desc * ||sigma_b||_1."""
    returns = np.asarray(mean_returns, dtype=np.float64).reshape(-1)
    u_ret = np.asarray(cal_return_uncertainty, dtype=np.float64).reshape(-1)
    sigma_b = np.asarray(desc_spread, dtype=np.float64)
    if sigma_b.ndim == 1:
        desc_l1 = np.abs(sigma_b)
    elif sigma_b.ndim == 2:
        desc_l1 = np.sum(np.abs(sigma_b), axis=-1)
    else:
        raise ValueError(f"desc_spread must be 1D or 2D; got shape {sigma_b.shape}")
    if not (returns.size == u_ret.size == desc_l1.size):
        raise ValueError("mean_returns, cal_return_uncertainty, and desc_spread sizes must match.")
    val_penalty = np.where(np.isnan(u_ret), np.nan, 0.0) if beta_val == 0.0 else beta_val * u_ret
    desc_penalty = np.where(np.isnan(desc_l1), np.nan, 0.0) if beta_desc == 0.0 else beta_desc * desc_l1
    return returns - val_penalty - desc_penalty


def filter_admissible(cal_return_uncertainty: ArrayLike, u_max: float) -> NDArray[np.bool_]:
    """Return boolean mask of candidates inside the offline calibration trust limit u_max."""
    u_ret = np.asarray(cal_return_uncertainty, dtype=np.float64).reshape(-1)
    return (np.isfinite(u_ret) | (u_ret == math.inf)) & (u_ret <= u_max)


class _SafeEvolutionStrategyEmitter(EvolutionStrategyEmitter):
    """EvolutionStrategyEmitter that resets to x0 if a restart occurs on an empty archive."""

    def tell(
        self,
        solution: Any,
        objective: Any,
        measures: Any,
        add_info: Any,
        **fields: Any,
    ) -> None:
        try:
            super().tell(solution, objective, measures, add_info, **fields)
        except IndexError:
            if not self.archive.empty:
                raise
            self._opt.reset(self.x0)
            self._ranker.reset(self, self.archive)
            self._restarts += 1


class UncertaintyCMAMAE:
    """GPU-batch-friendly CMA-MAE wrapper blocking out-of-support elites above u_max."""

    def __init__(
        self,
        solution_dim: int,
        u_max: float,
        config: QDConfig | None = None,
        x0: ArrayLike | None = None,
        emitter_x0s: Sequence[ArrayLike] | None = None,
        threshold_min: float = -1e4,
        seed: int = 42,
        es: str | None = None,
    ) -> None:
        if solution_dim < 1:
            raise ValueError("solution_dim must be >= 1.")
        u_max_f = float(u_max)
        if math.isnan(u_max_f) or u_max_f <= 0.0:
            raise ValueError(f"u_max must be > 0 (or math.inf); got {u_max!r}.")
        if not np.isfinite(threshold_min):
            raise ValueError("threshold_min must be finite for CMA-MAE threshold annealing.")

        self.solution_dim = solution_dim
        self.u_max = u_max_f
        self.config = config or QDConfig()
        self.threshold_min = float(threshold_min)
        # LM-MA-ES scales O(d) and requires solution_dim > 2 * batch_size for csigma < 1;
        # fall back to O(d) sep-CMA-ES on tiny low-dim problems where batch_size approaches d.
        self.es = (
            ("lm_ma_es" if solution_dim > 2 * self.config.batch_size else "sep_cma_es")
            if es is None
            else es
        )

        init_x0 = (
            np.zeros(solution_dim, dtype=np.float64)
            if x0 is None
            else np.asarray(x0, dtype=np.float64).reshape(solution_dim)
        )
        if emitter_x0s is not None:
            if len(emitter_x0s) != self.config.num_emitters:
                raise ValueError(
                    f"emitter_x0s length ({len(emitter_x0s)}) != num_emitters ({self.config.num_emitters})."
                )
            x0_list = [np.asarray(vec, dtype=np.float64).reshape(solution_dim) for vec in emitter_x0s]
        else:
            x0_list = [init_x0 for _ in range(self.config.num_emitters)]

        # Annealed archive guides CMA-MAE exploration; result_archive stores true best LCB elites.
        self.archive = GridArchive(
            solution_dim=solution_dim,
            dims=self.config.grid_dims,
            ranges=self.config.desc_ranges,
            learning_rate=self.config.learning_rate,
            threshold_min=self.threshold_min,
            seed=seed,
        )
        self.result_archive = GridArchive(
            solution_dim=solution_dim,
            dims=self.config.grid_dims,
            ranges=self.config.desc_ranges,
            learning_rate=1.0,
            threshold_min=self.threshold_min,
            seed=seed,
        )
        self.emitters = [
            _SafeEvolutionStrategyEmitter(
                self.archive,
                x0=x0_list[idx],
                sigma0=self.config.sigma0,
                bounds=[(-2.0, 2.0)] * solution_dim,
                es=self.es,
                ranker="imp",
                selection_rule="mu",
                restart_rule="basic",
                batch_size=self.config.batch_size,
                seed=seed + idx,
            )
            for idx in range(self.config.num_emitters)
        ]
        self.scheduler = Scheduler(self.archive, self.emitters, result_archive=self.result_archive)

    def ask(self) -> FloatArray:
        return np.asarray(self.scheduler.ask(), dtype=np.float64)

    def tell_scored(
        self,
        mean_returns: ArrayLike,
        descriptors: ArrayLike,
        cal_return_uncertainty: ArrayLike,
        desc_spread: ArrayLike,
    ) -> TellSummary:
        """Score batch with F_LCB, reject u_cal > u_max candidates, and update pyribs."""
        lcb = score_lcb(
            mean_returns=mean_returns,
            cal_return_uncertainty=cal_return_uncertainty,
            desc_spread=desc_spread,
            beta_val=self.config.beta_val,
            beta_desc=self.config.beta_desc,
        )
        measures = np.asarray(descriptors, dtype=np.float64)
        expected_desc_shape = (lcb.size, len(self.config.grid_dims))
        if measures.ndim != 2 or measures.shape != expected_desc_shape:
            raise ValueError(
                f"descriptors must have shape {expected_desc_shape}; got {measures.shape}."
            )

        measures_finite = np.all(np.isfinite(measures), axis=-1)
        admissible = (
            filter_admissible(cal_return_uncertainty, self.u_max)
            & np.isfinite(lcb)
            & measures_finite
        )
        # Keep rejected scores strictly below threshold_min (preventing admission/threshold updates)
        # while ranking smaller uncertainty violations higher so ES steers back into u_max support.
        u_arr = np.asarray(cal_return_uncertainty, dtype=np.float64).reshape(-1)
        finite_u = np.isfinite(u_arr)
        if math.isfinite(self.u_max):
            u_excess = np.where(finite_u, np.maximum(u_arr - self.u_max, 0.0), 1e6)
        else:
            u_excess = np.where(finite_u, 0.0, 1e6)
        rejected_scores = self.threshold_min - 1.0 - np.log1p(u_excess)
        filtered_objectives = np.where(admissible, lcb, rejected_scores)
        safe_measures = np.where(np.isfinite(measures), measures, 0.0)

        self.scheduler.tell(filtered_objectives, safe_measures)

        stats = self.result_archive.stats
        admitted_count = int(np.sum(admissible))
        return TellSummary(
            total_candidates=lcb.size,
            admitted_candidates=admitted_count,
            rejected_by_umax=lcb.size - admitted_count,
            archive_coverage=float(stats.coverage),
            qd_score=float(stats.qd_score),
        )

    def elites(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return (solutions, descriptors, lcb_objectives) stored in result_archive."""
        data = self.result_archive.data(return_type="dict")
        return (
            np.asarray(data["solution"], dtype=np.float64),
            np.asarray(data["measures"], dtype=np.float64),
            np.asarray(data["objective"], dtype=np.float64),
        )


def _prepare_start_states(
    start_states: Tensor,
    state_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    start_s = start_states.detach()
    if start_s.ndim == 1:
        start_s = start_s.unsqueeze(0)
    if start_s.ndim != 2 or start_s.shape[0] < 1 or start_s.shape[1] != state_dim:
        raise ValueError(
            f"start_states must have shape [B, {state_dim}] with B >= 1; got {tuple(start_s.shape)}"
        )
    return start_s.to(device=device, dtype=dtype)


def _unpack_rollout_np(
    packed_np: FloatArray,
    desc_dim: int,
    track_delta_spread: bool,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray | None]:
    j_hat = np.ascontiguousarray(packed_np[:, 0])
    val_spread = np.ascontiguousarray(packed_np[:, 1])
    b_end = 2 + desc_dim
    sb_end = b_end + desc_dim
    b_hat = np.ascontiguousarray(packed_np[:, 2:b_end])
    sigma_b = np.ascontiguousarray(packed_np[:, b_end:sb_end])
    dyn_spread = np.ascontiguousarray(packed_np[:, sb_end]) if track_delta_spread else None
    return j_hat, b_hat, val_spread, sigma_b, dyn_spread


@torch.inference_mode()
def _rollout_candidates_packed(
    world_model: ValueEnsemble,
    params: Tensor,
    start_s: Tensor,
    z_start: Tensor,
    policy_spec: PolicySpec,
    horizon: int,
    descriptor_fn: Callable[[Tensor, Tensor], Tensor],
    discount: float,
    track_delta_spread: bool,
    base_policy: nn.Module | None,
    track_value_spread: bool,
    split_b: int | None = None,
    bp_dev: torch.device | None = None,
    bp_dt: torch.dtype | None = None,
    uses_raw_state: bool = False,
) -> Tensor:
    anchor = world_model.state_delta_anchor
    p_count = params.shape[0]
    b_count = start_s.shape[0]
    k = world_model.config.ensemble_size
    d_z = world_model.config.latent_dim
    d_a = world_model.action_dim
    device, dtype = params.device, params.dtype

    w1, b1, w2, b2 = _unpack_policy_params(params, policy_spec)

    # 1. Generate each candidate's canonical H-step action sequence in head-0 latent space so
    # all K ensemble heads evaluate the exact same action sequence (matching calibrator.fit_horizon).
    z_pol = z_start.unsqueeze(0).expand(p_count, b_count, d_z)
    z_cur = z_start.view(1, 1, b_count, d_z).expand(k, p_count, b_count, d_z)
    returns = torch.zeros((k, p_count, b_count), device=device, dtype=dtype)

    cur_states = (
        start_s.view(1, 1, b_count, world_model.state_dim).expand(k, p_count, b_count, world_model.state_dim)
        if anchor is not None
        else None
    )
    state_returns = (
        torch.zeros((k, p_count, b_count), device=device, dtype=dtype)
        if (
            track_value_spread
            and (
                world_model.use_state_anchored_value_spread(horizon)
                if hasattr(world_model, "use_state_anchored_value_spread")
                else horizon <= world_model.config.online_window
            )
            and cur_states is not None
            and anchor is not None
        )
        else None
    )
    delta_spread_acc = (
        torch.zeros((p_count, b_count), device=device, dtype=dtype) if track_delta_spread else None
    )

    traj_steps: list[Tensor] = [cur_states if cur_states is not None else z_cur]
    action_pb_steps: list[Tensor] = []
    factor = 1.0

    for step in range(horizon):
        mean_states = (
            cur_states.mean(dim=0)
            if (uses_raw_state and cur_states is not None)
            else None
        )
        act_pb = _eval_unpacked_policy_actions(
            w1, b1, w2, b2, z_pol, policy_spec, base_policy, bp_dev, bp_dt, uses_raw_state, mean_states
        )
        action_pb_steps.append(act_pb)
        act_k = act_pb.unsqueeze(0).expand(k, p_count, b_count, d_a)

        za = torch.cat([z_cur, act_k], dim=-1)
        rew_k = world_model.reward_heads(za).squeeze(-1) * world_model.reward_std + world_model.reward_mean
        returns = returns + factor * rew_k
        dyn_delta = world_model.dynamics_heads(za)
        z_cur = z_cur + dyn_delta
        if step < horizon - 1:
            # Use the K-head ensemble mean latent directly (exact at step 0, saves H-1 extra dynamics_heads passes).
            z_pol = z_cur.mean(dim=0)

        if cur_states is not None and anchor is not None:
            if state_returns is not None:
                z_state_k = world_model.encode(cur_states, detach=True)
                state_returns = state_returns + factor * world_model.predict_rewards_k(z_state_k, act_k)
            cur_states = cur_states + anchor.predict_deltas_per_head(cur_states, act_k)
            traj_steps.append(cur_states)
            if track_delta_spread and delta_spread_acc is not None:
                step_spread = ((cur_states / anchor.obs_std).std(dim=0, unbiased=False) * anchor.spread_weights).sum(
                    dim=-1
                )
                delta_spread_acc = delta_spread_acc + step_spread
        else:
            traj_steps.append(z_cur)

        factor *= discount

    imagined_traj = torch.stack(traj_steps, dim=3)
    imagined_actions = torch.stack(action_pb_steps, dim=2).unsqueeze(0).expand(k, p_count, b_count, horizon, d_a)
    if anchor is None and getattr(descriptor_fn, "requires_state_space", False):
        raise ValueError(
            "descriptor_fn requires state-space rollouts, but world_model.state_delta_anchor is None."
        )
    try:
        desc_raw = descriptor_fn(imagined_traj, imagined_actions)
        if desc_raw.device != device or desc_raw.dtype != dtype:
            desc_raw = desc_raw.to(device=device, dtype=dtype)
    except (IndexError, RuntimeError) as exc:
        if anchor is None:
            raise ValueError(
                "descriptor_fn failed on latent trajectories because world_model.state_delta_anchor is None; "
                "enable use_state_delta_anchor=True for state-space descriptors."
            ) from exc
        raise

    if desc_raw.ndim == 4:
        if desc_raw.shape[:3] != (k, p_count, b_count):
            raise ValueError(
                f"4D descriptor_fn output must have leading shape {(k, p_count, b_count)}; "
                f"got {tuple(desc_raw.shape)}"
            )
        desc_per_head = desc_raw
    elif desc_raw.ndim == 3:
        if desc_raw.shape[:2] != (p_count, b_count):
            raise ValueError(
                f"3D descriptor_fn output must have leading shape {(p_count, b_count)}; "
                f"got {tuple(desc_raw.shape)}"
            )
        desc_per_head = desc_raw.unsqueeze(0).expand(k, p_count, b_count, -1)
    else:
        raise ValueError(
            f"descriptor_fn must return shape [K, P, B, D_c] or [P, B, D_c]; got {tuple(desc_raw.shape)}"
        )

    if desc_per_head.shape[-1] != world_model.desc_dim:
        raise ValueError(
            f"descriptor_fn last dim ({desc_per_head.shape[-1]}) != world_model.desc_dim ({world_model.desc_dim})."
        )

    returns = returns + factor * world_model.predict_values_k(z_cur, desc_per_head)
    if state_returns is not None and cur_states is not None:
        # Match ValueEnsemble.rollout_return_stats so QD value spread shares the calibrated state-anchored scale.
        z_state_end = world_model.encode(cur_states, detach=True)
        state_returns = state_returns + factor * world_model.predict_values_k(z_state_end, desc_per_head)
        val_spread_t = state_returns.std(dim=0, unbiased=False)
    else:
        val_spread_t = returns.std(dim=0, unbiased=False)

    def _pack_slice(b_start: int, b_end: int) -> Tensor:
        j_sl = returns[:, :, b_start:b_end].mean(dim=(0, 2)).unsqueeze(-1)
        val_sl = val_spread_t[:, b_start:b_end].mean(dim=1).unsqueeze(-1)
        if desc_raw.ndim == 4:
            desc_sl = desc_per_head[:, :, b_start:b_end, :]
            b_sl = desc_sl.mean(dim=(0, 2))
            sb_sl = desc_sl.std(dim=0, unbiased=False).mean(dim=1)
        else:
            desc_sl = desc_raw[:, b_start:b_end, :]
            b_sl = desc_sl.mean(dim=1)
            sb_sl = torch.zeros_like(b_sl)
        parts = [j_sl, val_sl, b_sl, sb_sl]
        if track_delta_spread and delta_spread_acc is not None:
            dyn_sl = (delta_spread_acc[:, b_start:b_end] / float(horizon)).mean(dim=1).unsqueeze(-1)
            parts.append(dyn_sl)
        return torch.cat(parts, dim=-1)

    if split_b is None:
        return _pack_slice(0, b_count)
    return torch.cat([_pack_slice(0, split_b), _pack_slice(split_b, b_count)], dim=-1)


class _RolloutGraphRunner:
    """Local fixed-shape CUDA Graph runner for evolve_repertoire iterations with eager fallback."""

    def __init__(
        self,
        world_model: ValueEnsemble,
        combined_s: Tensor,
        z_start: Tensor,
        split_b: int | None,
        policy_spec: PolicySpec,
        horizon: int,
        descriptor_fn: Callable[[Tensor, Tensor], Tensor],
        discount: float,
        track_delta_spread: bool,
        base_policy: nn.Module | None,
        bp_dev: torch.device | None,
        bp_dt: torch.dtype | None,
        uses_raw_state: bool,
    ) -> None:
        self.world_model = world_model
        self.combined_s = combined_s
        self.z_start = z_start
        self.split_b = split_b
        self.policy_spec = policy_spec
        self.horizon = horizon
        self.descriptor_fn = descriptor_fn
        self.discount = discount
        self.track_delta_spread = track_delta_spread
        self.base_policy = base_policy
        self.bp_dev = bp_dev
        self.bp_dt = bp_dt
        self.uses_raw_state = uses_raw_state
        self.device = combined_s.device
        self.dtype = combined_s.dtype
        self._graph: torch.cuda.CUDAGraph | None = None
        self._captured_p: int = -1
        self._static_params: Tensor | None = None
        self._static_out: Tensor | None = None
        self._disabled: bool = not (
            self.device.type == "cuda"
            and self.dtype == torch.float32
            and (bp_dev is None or bp_dev == self.device)
        )

    def _run_packed(self, params: Tensor) -> Tensor:
        return _rollout_candidates_packed(
            world_model=self.world_model,
            params=params,
            start_s=self.combined_s,
            z_start=self.z_start,
            policy_spec=self.policy_spec,
            horizon=self.horizon,
            descriptor_fn=self.descriptor_fn,
            discount=self.discount,
            track_delta_spread=self.track_delta_spread,
            base_policy=self.base_policy,
            track_value_spread=True,
            split_b=self.split_b,
            bp_dev=self.bp_dev,
            bp_dt=self.bp_dt,
            uses_raw_state=self.uses_raw_state,
        )

    def _solutions_to_cpu_tensor(self, solutions: NDArray[Any]) -> Tensor:
        if self.dtype == torch.float32:
            arr = np.ascontiguousarray(solutions, dtype=np.float32)
            return torch.from_numpy(arr)
        return torch.as_tensor(solutions, dtype=self.dtype)

    @torch.no_grad()
    def __call__(self, solutions: NDArray[Any]) -> FloatArray:
        if isinstance(solutions, Tensor):
            params_src = solutions.detach()
            if params_src.ndim != 2 or params_src.shape[0] < 1 or params_src.shape[1] != self.policy_spec.param_dim:
                raise ValueError(
                    f"solutions must have shape [P, {self.policy_spec.param_dim}] with P >= 1; "
                    f"got {tuple(params_src.shape)}"
                )
            p_count = int(params_src.shape[0])
            params_for_copy = params_src.to(device=self.device, dtype=self.dtype)
        else:
            sol_arr = np.asarray(solutions)
            if sol_arr.ndim != 2 or sol_arr.shape[0] < 1 or sol_arr.shape[1] != self.policy_spec.param_dim:
                raise ValueError(
                    f"solutions must have shape [P, {self.policy_spec.param_dim}] with P >= 1; "
                    f"got {tuple(sol_arr.shape)}"
                )
            p_count = int(sol_arr.shape[0])
            params_for_copy = self._solutions_to_cpu_tensor(sol_arr)

        if self._disabled:
            params_dev = params_for_copy.to(device=self.device, dtype=self.dtype)
            return self._run_packed(params_dev).detach().cpu().numpy().astype(np.float64)

        if self._graph is None:
            static_params = torch.empty((p_count, self.policy_spec.param_dim), device=self.device, dtype=self.dtype)
            static_params.copy_(params_for_copy)
            capture_stream = torch.cuda.Stream(device=self.device)
            capture_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(capture_stream):
                warmup_out = self._run_packed(static_params)
            try:
                with torch.cuda.stream(capture_stream):
                    graph = torch.cuda.CUDAGraph()
                    with cuda_graph_capture_guard(), torch.cuda.graph(graph, stream=capture_stream):
                        static_out = self._run_packed(static_params)
                torch.cuda.current_stream(self.device).wait_stream(capture_stream)
                self._graph = graph
                self._captured_p = p_count
                self._static_params = static_params
                self._static_out = static_out
            except RuntimeError:
                torch.cuda.current_stream(self.device).wait_stream(capture_stream)
                self._disabled = True
            return warmup_out.detach().cpu().numpy().astype(np.float64)

        if p_count == self._captured_p and self._static_params is not None and self._static_out is not None:
            self._static_params.copy_(params_for_copy)
            self._graph.replay()
            return self._static_out.detach().cpu().numpy().astype(np.float64)

        params_dev = params_for_copy.to(device=self.device, dtype=self.dtype)
        return self._run_packed(params_dev).detach().cpu().numpy().astype(np.float64)


@torch.no_grad()
def _rollout_candidates_in_world_model(
    world_model: ValueEnsemble,
    solutions: NDArray[Any],
    start_states: Tensor,
    policy_spec: PolicySpec,
    horizon: int,
    descriptor_fn: Callable[[Tensor, Tensor], Tensor],
    gamma: float | None = None,
    track_delta_spread: bool = False,
    require_state_anchor: bool = False,
    base_policy: nn.Module | None = None,
    track_value_spread: bool = True,
    *,
    pre_encoded_z: Tensor | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray | None]:
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    anchor = world_model.state_delta_anchor
    if (track_delta_spread or require_state_anchor) and anchor is None:
        raise ValueError(
            "world_model.state_delta_anchor is required for state-space descriptors or state-delta uncertainty."
        )

    wm_param = next(world_model.parameters())
    device, dtype = wm_param.device, wm_param.dtype
    start_s = _prepare_start_states(start_states, world_model.state_dim, device, dtype)
    params = torch.as_tensor(solutions, device=device, dtype=dtype)
    if params.ndim != 2 or params.shape[0] < 1 or params.shape[1] != policy_spec.param_dim:
        raise ValueError(
            f"solutions must have shape [P, {policy_spec.param_dim}] with P >= 1; got {tuple(params.shape)}"
        )

    discount = world_model.config.gamma if gamma is None else gamma
    z_start = (
        world_model.encode(start_s, detach=True)
        if pre_encoded_z is None
        else pre_encoded_z.detach().to(device=device, dtype=dtype)
    )
    bp_dev, bp_dt, uses_raw_state = _resolve_base_policy_meta(base_policy)
    packed = _rollout_candidates_packed(
        world_model=world_model,
        params=params,
        start_s=start_s,
        z_start=z_start,
        policy_spec=policy_spec,
        horizon=horizon,
        descriptor_fn=descriptor_fn,
        discount=discount,
        track_delta_spread=track_delta_spread,
        base_policy=base_policy,
        track_value_spread=track_value_spread,
        split_b=None,
        bp_dev=bp_dev,
        bp_dt=bp_dt,
        uses_raw_state=uses_raw_state,
    )
    packed_np = packed.detach().cpu().numpy().astype(np.float64)
    return _unpack_rollout_np(packed_np, world_model.desc_dim, track_delta_spread)


@torch.no_grad()
def evaluate_policies_imagined_return(
    world_model: ValueEnsemble,
    solutions: NDArray[Any],
    start_states: Tensor,
    policy_spec: PolicySpec,
    horizon: int,
    descriptor_fn: Callable[[Tensor, Tensor], Tensor],
    gamma: float | None = None,
    require_state_anchor: bool = False,
    base_policy: nn.Module | None = None,
) -> FloatArray:
    """Return unpenalized imagined discounted return J_hat_gamma(theta) on paired start_states."""
    j_hat_np, _, _, _, _ = _rollout_candidates_in_world_model(
        world_model=world_model,
        solutions=solutions,
        start_states=start_states,
        policy_spec=policy_spec,
        horizon=horizon,
        descriptor_fn=descriptor_fn,
        gamma=gamma,
        track_delta_spread=False,
        require_state_anchor=require_state_anchor,
        base_policy=base_policy,
        track_value_spread=False,
    )
    return j_hat_np


def _calibrate_rollout_uncertainty(
    calibrator: MondrianEnsembleCalibrator,
    horizon: int,
    uncertainty_source: str,
    j_hat_np: FloatArray,
    b_hat_np: FloatArray,
    val_spread_np: FloatArray,
    sigma_b_np: FloatArray,
    dyn_spread_np: FloatArray | None,
) -> tuple[FloatArray, NDArray[np.bool_]]:
    p_count = j_hat_np.shape[0]
    spread_finite = np.isfinite(val_spread_np)
    if dyn_spread_np is not None:
        spread_finite = spread_finite & np.isfinite(dyn_spread_np)
    finite_mask = (
        np.isfinite(j_hat_np)
        & spread_finite
        & np.all(np.isfinite(b_hat_np), axis=-1)
        & np.all(np.isfinite(sigma_b_np), axis=-1)
    )
    u_cal_h = np.full(p_count, np.inf, dtype=np.float64)
    if np.any(finite_mask):
        raw_spread_fin = calibrator.combine_spreads(
            horizon,
            val_spread_np[finite_mask],
            None if dyn_spread_np is None else dyn_spread_np[finite_mask],
            uncertainty_source,
        )
        u_cal_h[finite_mask] = calibrator.scale(
            horizon, j_hat_np[finite_mask], raw_spread_fin
        )
    return u_cal_h, finite_mask


@torch.no_grad()
def evaluate_candidates_in_world_model(
    world_model: ValueEnsemble,
    calibrator: MondrianEnsembleCalibrator,
    solutions: NDArray[Any],
    start_states: Tensor,
    policy_spec: PolicySpec,
    horizon: int,
    descriptor_fn: Callable[[Tensor, Tensor], Tensor],
    uncertainty_source: str = "value",
    gamma: float | None = None,
    require_state_anchor: bool = False,
    base_policy: nn.Module | None = None,
    mid_states: Tensor | None = None,
    mid_weight: float = 0.5,
    *,
    _precomputed_states: tuple[Tensor, Tensor, int | None] | None = None,
    _graph_runner: _RolloutGraphRunner | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Vectorized GPU H-step K-head rollout returning (J_hat, b_hat, u_cal_H, sigma_b)."""
    if uncertainty_source not in {"value", "state_delta", "max", "rms"}:
        raise ValueError("uncertainty_source must be 'value', 'state_delta', 'max', or 'rms'.")
    if not math.isfinite(mid_weight) or not (0.0 <= mid_weight <= 1.0):
        raise ValueError(f"mid_weight must lie in [0, 1]; got {mid_weight}.")
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")

    track_delta = uncertainty_source in {"state_delta", "max", "rms"}
    if (track_delta or require_state_anchor) and world_model.state_delta_anchor is None:
        raise ValueError(
            "world_model.state_delta_anchor is required for state-space descriptors or state-delta uncertainty."
        )

    if _graph_runner is not None:
        packed_np = _graph_runner(solutions)
        split_b = _graph_runner.split_b
    else:
        wm_param = next(world_model.parameters())
        device, dtype = wm_param.device, wm_param.dtype
        params = torch.as_tensor(solutions, device=device, dtype=dtype)
        if params.ndim != 2 or params.shape[0] < 1 or params.shape[1] != policy_spec.param_dim:
            raise ValueError(
                f"solutions must have shape [P, {policy_spec.param_dim}] with P >= 1; got {tuple(params.shape)}"
            )
        if _precomputed_states is not None:
            combined_s, z_start, split_b = _precomputed_states
        else:
            start_s0 = _prepare_start_states(start_states, world_model.state_dim, device, dtype)
            if mid_states is not None:
                mid_s = _prepare_start_states(mid_states, world_model.state_dim, device, dtype)
                combined_s = torch.cat([start_s0, mid_s], dim=0)
                split_b = int(start_s0.shape[0])
            else:
                combined_s = start_s0
                split_b = None
            z_start = world_model.encode(combined_s, detach=True)
        discount = world_model.config.gamma if gamma is None else gamma
        bp_dev, bp_dt, uses_raw_state = _resolve_base_policy_meta(base_policy)
        packed = _rollout_candidates_packed(
            world_model=world_model,
            params=params,
            start_s=combined_s,
            z_start=z_start,
            policy_spec=policy_spec,
            horizon=horizon,
            descriptor_fn=descriptor_fn,
            discount=discount,
            track_delta_spread=track_delta,
            base_policy=base_policy,
            track_value_spread=True,
            split_b=split_b,
            bp_dev=bp_dev,
            bp_dt=bp_dt,
            uses_raw_state=uses_raw_state,
        )
        packed_np = packed.detach().cpu().numpy().astype(np.float64)

    cols_per_half = 2 + 2 * world_model.desc_dim + (1 if track_delta else 0)
    j_0, b_hat_np, val_spread_0, sigma_b_np, dyn_spread_0 = _unpack_rollout_np(
        packed_np[:, :cols_per_half], world_model.desc_dim, track_delta
    )
    u_0, finite_0 = _calibrate_rollout_uncertainty(
        calibrator, horizon, uncertainty_source, j_0, b_hat_np, val_spread_0, sigma_b_np, dyn_spread_0
    )

    if split_b is not None:
        j_mid, b_mid, val_spread_mid, sigma_b_mid, dyn_spread_mid = _unpack_rollout_np(
            packed_np[:, cols_per_half:], world_model.desc_dim, track_delta
        )
        u_mid, finite_mid = _calibrate_rollout_uncertainty(
            calibrator, horizon, uncertainty_source, j_mid, b_mid, val_spread_mid, sigma_b_mid, dyn_spread_mid
        )
        finite_mask = finite_0 & finite_mid
        j_hat_np = (1.0 - mid_weight) * j_0 + mid_weight * j_mid
        b_hat_np = b_mid
        sigma_b_np = np.maximum(sigma_b_np, sigma_b_mid)
        u_cal_h = np.maximum(u_0, u_mid)
    else:
        finite_mask = finite_0
        j_hat_np = j_0
        u_cal_h = u_0

    if not np.all(finite_mask):
        j_hat_np = np.where(finite_mask, j_hat_np, -1e9)
        b_hat_np = np.where(finite_mask[:, None], b_hat_np, 0.0)
        sigma_b_np = np.where(finite_mask[:, None], sigma_b_np, 0.0)
        u_cal_h = np.where(finite_mask, u_cal_h, np.inf)

    return j_hat_np, b_hat_np, u_cal_h, sigma_b_np


@torch.inference_mode()
def _rollout_elites_closed_loop_per_head(
    world_model: ValueEnsemble,
    params: Tensor,
    combined_s: Tensor,
    policy_spec: PolicySpec,
    horizon: int,
    descriptor_fn: Callable[[Tensor, Tensor], Tensor],
    base_policy: nn.Module | None,
    split_b: int | None,
) -> tuple[FloatArray, FloatArray]:
    """Roll out each ensemble head k closed-loop so action-only descriptors reflect state-feedback spread."""
    anchor = world_model.state_delta_anchor
    p_count = int(params.shape[0])
    b_count = int(combined_s.shape[0])
    k = world_model.config.ensemble_size
    d_z = world_model.config.latent_dim
    d_a = world_model.action_dim
    device, dtype = params.device, params.dtype

    w1, b1, w2, b2 = _unpack_policy_params(params, policy_spec)
    bp_dev, bp_dt, uses_raw_state = _resolve_base_policy_meta(base_policy)

    z_start = world_model.encode(combined_s, detach=True)
    z_cur = z_start.view(1, 1, b_count, d_z).expand(k, p_count, b_count, d_z)
    cur_states = (
        combined_s.view(1, 1, b_count, world_model.state_dim).expand(k, p_count, b_count, world_model.state_dim)
        if anchor is not None
        else None
    )
    traj_steps: list[Tensor] = [cur_states if cur_states is not None else z_cur]
    act_steps: list[Tensor] = []

    w1_k = w1.unsqueeze(0).expand(k, p_count, d_z, policy_spec.hidden_dim).reshape(k * p_count, d_z, policy_spec.hidden_dim)
    b1_k = b1.unsqueeze(0).expand(k, p_count, 1, policy_spec.hidden_dim).reshape(k * p_count, 1, policy_spec.hidden_dim)
    w2_k = w2.unsqueeze(0).expand(k, p_count, policy_spec.hidden_dim, d_a).reshape(k * p_count, policy_spec.hidden_dim, d_a)
    b2_k = b2.unsqueeze(0).expand(k, p_count, 1, d_a).reshape(k * p_count, 1, d_a)

    for _ in range(horizon):
        z_kp = z_cur.reshape(k * p_count, b_count, d_z)
        s_kp = cur_states.reshape(k * p_count, b_count, world_model.state_dim) if (uses_raw_state and cur_states is not None) else None
        act_kp = _eval_unpacked_policy_actions(
            w1_k, b1_k, w2_k, b2_k, z_kp, policy_spec, base_policy, bp_dev, bp_dt, uses_raw_state, s_kp
        )
        act_k = act_kp.reshape(k, p_count, b_count, d_a)
        act_steps.append(act_k)
        za = torch.cat([z_cur, act_k], dim=-1)
        z_cur = z_cur + world_model.dynamics_heads(za)
        if cur_states is not None and anchor is not None:
            cur_states = cur_states + anchor.predict_deltas_per_head(cur_states, act_k)
            traj_steps.append(cur_states)
        else:
            traj_steps.append(z_cur)

    imagined_traj = torch.stack(traj_steps, dim=3)
    imagined_actions = torch.stack(act_steps, dim=3)
    desc_raw = descriptor_fn(imagined_traj, imagined_actions)
    if desc_raw.device != device or desc_raw.dtype != dtype:
        desc_raw = desc_raw.to(device=device, dtype=dtype)
    desc_k = (
        desc_raw.unsqueeze(0).expand(k, p_count, b_count, -1)
        if desc_raw.ndim == 3
        else desc_raw
    )

    def _slice_stats(b_lo: int, b_hi: int) -> tuple[FloatArray, FloatArray]:
        sl = desc_k[:, :, b_lo:b_hi, :]
        mean_np = sl.mean(dim=(0, 2)).detach().cpu().numpy().astype(np.float64)
        std_np = sl.std(dim=0, unbiased=False).mean(dim=1).detach().cpu().numpy().astype(np.float64)
        return mean_np, std_np

    if split_b is None:
        return _slice_stats(0, b_count)
    b0, s0 = _slice_stats(0, split_b)
    bm, sm = _slice_stats(split_b, b_count)
    return np.maximum(b0, bm), np.maximum(s0, sm)


@torch.no_grad()
def compute_elite_descriptor_uncertainty(
    world_model: ValueEnsemble,
    calibrator: MondrianEnsembleCalibrator,
    elite_solutions: NDArray[Any],
    start_states: Tensor,
    policy_spec: PolicySpec,
    horizon: int,
    descriptor_fn: Callable[[Tensor, Tensor], Tensor],
    *,
    uncertainty_source: str = "rms",
    gamma: float | None = None,
    base_policy: nn.Module | None = None,
    mid_states: Tensor | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Compute (d_hat_upper_WM, u_desc_cal^(H)) with closed-loop per-head epistemic spread."""
    del uncertainty_source, gamma
    sols = np.asarray(elite_solutions, dtype=np.float64)
    if sols.ndim != 2 or sols.shape[0] < 1:
        raise ValueError(f"elite_solutions must have shape [M>=1, P]; got {sols.shape}.")
    wm_param = next(world_model.parameters())
    wm_device, wm_dtype = wm_param.device, wm_param.dtype
    was_training = world_model.training
    world_model.eval()
    try:
        start_s0 = _prepare_start_states(start_states, world_model.state_dim, wm_device, wm_dtype)
        if mid_states is not None:
            mid_s = _prepare_start_states(mid_states, world_model.state_dim, wm_device, wm_dtype)
            combined_s = torch.cat([start_s0, mid_s], dim=0)
            split_b: int | None = int(start_s0.shape[0])
        else:
            combined_s = start_s0
            split_b = None
        params_t = torch.as_tensor(sols, device=wm_device, dtype=wm_dtype)
        b_upper, sigma_upper = _rollout_elites_closed_loop_per_head(
            world_model=world_model,
            params=params_t,
            combined_s=combined_s,
            policy_spec=policy_spec,
            horizon=horizon,
            descriptor_fn=descriptor_fn,
            base_policy=base_policy,
            split_b=split_b,
        )
    finally:
        world_model.train(was_training)
    u_desc_cal = calibrator.scale_descriptor(horizon, np.maximum(sigma_upper, 0.0))
    return b_upper, np.asarray(u_desc_cal, dtype=np.float64)


@torch.no_grad()
def compute_bc_descriptor(
    world_model: ValueEnsemble,
    calibrator: MondrianEnsembleCalibrator,
    start_states: Tensor,
    policy_spec: PolicySpec,
    descriptor_fn: Callable[[Tensor, Tensor], Tensor],
    horizon: int,
    uncertainty_source: str = "value",
    base_policy: nn.Module | None = None,
    *,
    mid_states: Tensor | None = None,
    _precomputed_states: tuple[Tensor, Tensor, int | None] | None = None,
) -> FloatArray:
    """Evaluate theta=0 inside the world model (using mid_states when supplied) to obtain c_bc."""
    zero_param = np.zeros((1, policy_spec.param_dim), dtype=np.float64)
    _, b_hat, _, _ = evaluate_candidates_in_world_model(
        world_model=world_model,
        calibrator=calibrator,
        solutions=zero_param,
        start_states=start_states,
        policy_spec=policy_spec,
        horizon=horizon,
        descriptor_fn=descriptor_fn,
        uncertainty_source=uncertainty_source,
        base_policy=base_policy,
        mid_states=mid_states,
        _precomputed_states=_precomputed_states,
    )
    c_bc = np.asarray(b_hat[0], dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(c_bc)):
        raise ValueError("compute_bc_descriptor produced non-finite values.")
    return c_bc


def _estimate_threshold_min(
    world_model: ValueEnsemble,
    calibrator: MondrianEnsembleCalibrator,
    start_states: Tensor,
    policy_spec: PolicySpec,
    descriptor_fn: Callable[[Tensor, Tensor], Tensor],
    effective_cfg: QDConfig,
    horizon: int,
    u_max: float,
    seed: int,
    uncertainty_source: str,
    require_state_anchor: bool,
    base_policy: nn.Module | None = None,
    mid_states: Tensor | None = None,
    mid_weight: float = 0.5,
    *,
    _precomputed_states: tuple[Tensor, Tensor, int | None] | None = None,
) -> float:
    """Derive scale-matched CMA-MAE threshold_min from the initial candidate LCB distribution."""
    probe_rng = np.random.default_rng(seed)
    probe_count = max(effective_cfg.batch_size, min(effective_cfg.batch_size * effective_cfg.num_emitters, 64))
    probe_solutions = probe_rng.normal(0.0, effective_cfg.sigma0, size=(probe_count, policy_spec.param_dim))
    j_hat, _, u_cal_h, sigma_b = evaluate_candidates_in_world_model(
        world_model=world_model,
        calibrator=calibrator,
        solutions=probe_solutions,
        start_states=start_states,
        policy_spec=policy_spec,
        horizon=horizon,
        descriptor_fn=descriptor_fn,
        uncertainty_source=uncertainty_source,
        require_state_anchor=require_state_anchor,
        base_policy=base_policy,
        mid_states=mid_states,
        mid_weight=mid_weight,
        _precomputed_states=_precomputed_states,
    )
    lcb = score_lcb(j_hat, u_cal_h, sigma_b, effective_cfg.beta_val, effective_cfg.beta_desc)
    admissible = filter_admissible(u_cal_h, u_max)
    finite_lcb = lcb[admissible & np.isfinite(lcb)]
    if finite_lcb.size == 0:
        finite_lcb = lcb[np.isfinite(lcb)]
    if finite_lcb.size > 0:
        lo = float(np.min(finite_lcb))
        spread = float(np.std(finite_lcb))
        margin = max(2.0 * spread, 0.25 * abs(lo), 0.25)
        return lo - margin

    edges = calibrator.get_table(horizon).bin_edges
    base = float(edges[0]) if edges.size else 0.0
    u_term = effective_cfg.beta_val * (u_max if math.isfinite(u_max) else 0.0)
    return base - u_term - max(0.25 * abs(base), 1.0)


def evolve_repertoire(
    world_model: ValueEnsemble,
    calibrator: MondrianEnsembleCalibrator,
    start_states: Tensor,
    policy_spec: PolicySpec,
    descriptor_fn: Callable[[Tensor, Tensor], Tensor],
    qd_cfg: QDConfig,
    horizon: int,
    seed: int = 42,
    uncertainty_source: str = "value",
    unpenalized: bool = False,
    threshold_min: float | None = None,
    require_state_anchor: bool = False,
    base_policy: nn.Module | None = None,
    nominal_policy: nn.Module | None = None,
    mid_states: Tensor | None = None,
    mid_weight: float = 0.5,
) -> tuple[UncertaintyCMAMAE, dict[str, Any]]:
    """Run CMA-MAE inside the world model; unpenalized=True runs the DA-QD ablation."""
    if uncertainty_source not in {"value", "state_delta", "max", "rms"}:
        raise ValueError("uncertainty_source must be 'value', 'state_delta', 'max', or 'rms'.")
    if not math.isfinite(mid_weight) or not (0.0 <= mid_weight <= 1.0):
        raise ValueError(f"mid_weight must lie in [0, 1]; got {mid_weight}.")
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    track_delta = uncertainty_source in {"state_delta", "max", "rms"}
    if (track_delta or require_state_anchor) and world_model.state_delta_anchor is None:
        raise ValueError(
            "world_model.state_delta_anchor is required for state-space descriptors or state-delta uncertainty."
        )

    effective_cfg = replace(qd_cfg, beta_val=0.0, beta_desc=0.0) if unpenalized else qd_cfg
    u_max = math.inf if unpenalized else calibrator.u_max(horizon)

    wm_param = next(world_model.parameters())
    wm_device, wm_dtype = wm_param.device, wm_param.dtype
    with torch.no_grad():
        start_s0 = _prepare_start_states(start_states, world_model.state_dim, wm_device, wm_dtype)
        if mid_states is not None:
            mid_s = _prepare_start_states(mid_states, world_model.state_dim, wm_device, wm_dtype)
            combined_s = torch.cat([start_s0, mid_s], dim=0)
            split_b: int | None = int(start_s0.shape[0])
        else:
            combined_s = start_s0
            split_b = None
        z_start_combined = world_model.encode(combined_s, detach=True)
    precomputed_combined = (combined_s, z_start_combined, split_b)

    resolved_threshold_min = (
        _estimate_threshold_min(
            world_model=world_model,
            calibrator=calibrator,
            start_states=start_states,
            policy_spec=policy_spec,
            descriptor_fn=descriptor_fn,
            effective_cfg=effective_cfg,
            horizon=horizon,
            u_max=u_max,
            seed=seed,
            uncertainty_source=uncertainty_source,
            require_state_anchor=require_state_anchor,
            base_policy=base_policy,
            mid_states=mid_states,
            mid_weight=mid_weight,
            _precomputed_states=precomputed_combined,
        )
        if threshold_min is None
        else float(threshold_min)
    )

    init_rng = np.random.default_rng(seed + 101)
    emitter_x0s = [np.zeros(policy_spec.param_dim, dtype=np.float64)] + [
        np.clip(init_rng.normal(0.0, effective_cfg.sigma0, size=policy_spec.param_dim), -1.99, 1.99)
        for _ in range(effective_cfg.num_emitters - 1)
    ]

    qd = UncertaintyCMAMAE(
        solution_dim=policy_spec.param_dim,
        u_max=u_max,
        config=effective_cfg,
        emitter_x0s=emitter_x0s,
        threshold_min=resolved_threshold_min,
        seed=seed,
    )

    # Seed archive with the exact zero-residual anchor (pure base_policy) + bounded multi-scale probes.
    seed_parts = [np.zeros((1, policy_spec.param_dim), dtype=np.float64)]
    for scale in (0.5 * effective_cfg.sigma0, effective_cfg.sigma0, 1.5 * effective_cfg.sigma0):
        seed_parts.append(np.clip(init_rng.normal(0.0, scale, size=(16, policy_spec.param_dim)), -2.0, 2.0))
    seed_sols = np.concatenate(seed_parts, axis=0)
    seed_j, seed_b, seed_u, seed_sb = evaluate_candidates_in_world_model(
        world_model=world_model,
        calibrator=calibrator,
        solutions=seed_sols,
        start_states=start_states,
        policy_spec=policy_spec,
        horizon=horizon,
        descriptor_fn=descriptor_fn,
        uncertainty_source=uncertainty_source,
        require_state_anchor=require_state_anchor,
        base_policy=base_policy,
        mid_states=mid_states,
        mid_weight=mid_weight,
        _precomputed_states=precomputed_combined,
    )
    seed_lcb = score_lcb(seed_j, seed_u, seed_sb, effective_cfg.beta_val, effective_cfg.beta_desc)
    seed_ok = filter_admissible(seed_u, u_max) & np.isfinite(seed_lcb) & (seed_lcb > resolved_threshold_min)
    if np.any(seed_ok):
        qd.archive.add(seed_sols[seed_ok], seed_lcb[seed_ok], seed_b[seed_ok])
        qd.result_archive.add(seed_sols[seed_ok], seed_lcb[seed_ok], seed_b[seed_ok])

    bc_desc_vec = (
        compute_bc_descriptor(
            world_model=world_model,
            calibrator=calibrator,
            start_states=start_states,
            policy_spec=policy_spec,
            descriptor_fn=descriptor_fn,
            horizon=horizon,
            uncertainty_source=uncertainty_source,
            base_policy=nominal_policy,
            mid_states=mid_states,
            _precomputed_states=precomputed_combined,
        )
        if nominal_policy is not None and nominal_policy is not base_policy
        else seed_b[0]
    )
    history: dict[str, Any] = {
        "coverage": [],
        "qd_score": [],
        "admitted": [],
        "rejected": [],
        "mean_return": [],
        "max_return": [],
        "mean_u_cal": [],
        "u_max": float(u_max),
        "threshold_min": float(resolved_threshold_min),
        "es": qd.es,
        "unpenalized": bool(unpenalized),
        "bc_descriptor": [float(x) for x in bc_desc_vec],
    }

    bp_dev, bp_dt, uses_raw_state = _resolve_base_policy_meta(base_policy)
    graph_runner = (
        _RolloutGraphRunner(
            world_model=world_model,
            combined_s=combined_s,
            z_start=z_start_combined,
            split_b=split_b,
            policy_spec=policy_spec,
            horizon=horizon,
            descriptor_fn=descriptor_fn,
            discount=world_model.config.gamma,
            track_delta_spread=track_delta,
            base_policy=base_policy,
            bp_dev=bp_dev,
            bp_dt=bp_dt,
            uses_raw_state=uses_raw_state,
        )
        if effective_cfg.iterations >= 2
        else None
    )

    total_admitted = 0
    total_rejected = 0
    for _ in range(effective_cfg.iterations):
        solutions = qd.ask()
        j_hat, b_hat, u_cal_h, sigma_b = evaluate_candidates_in_world_model(
            world_model=world_model,
            calibrator=calibrator,
            solutions=solutions,
            start_states=start_states,
            policy_spec=policy_spec,
            horizon=horizon,
            descriptor_fn=descriptor_fn,
            uncertainty_source=uncertainty_source,
            require_state_anchor=require_state_anchor,
            base_policy=base_policy,
            mid_states=mid_states,
            mid_weight=mid_weight,
            _precomputed_states=precomputed_combined,
            _graph_runner=graph_runner,
        )
        summary = qd.tell_scored(j_hat, b_hat, u_cal_h, sigma_b)
        total_admitted += summary.admitted_candidates
        total_rejected += summary.rejected_by_umax

        finite_u = u_cal_h[np.isfinite(u_cal_h)]
        finite_j = j_hat[np.isfinite(u_cal_h)]
        history["coverage"].append(summary.archive_coverage)
        history["qd_score"].append(summary.qd_score)
        history["admitted"].append(summary.admitted_candidates)
        history["rejected"].append(summary.rejected_by_umax)
        history["mean_return"].append(float(np.mean(finite_j)) if finite_j.size else float("nan"))
        history["max_return"].append(float(np.max(finite_j)) if finite_j.size else float("nan"))
        history["mean_u_cal"].append(float(np.mean(finite_u)) if finite_u.size else float("inf"))

    elites_sol, _, _ = qd.elites()
    history["num_elites"] = int(elites_sol.shape[0])
    history["final_coverage"] = float(history["coverage"][-1]) if history["coverage"] else 0.0
    history["final_qd_score"] = float(history["qd_score"][-1]) if history["qd_score"] else 0.0
    history["total_admitted"] = total_admitted
    history["total_rejected"] = total_rejected
    return qd, history
