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
from calibqd.world_model import ValueEnsemble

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


def batched_policy_actions(
    params: Tensor,
    latents: Tensor,
    spec: PolicySpec,
    base_policy: nn.Module | None = None,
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
        if bp_param is not None and (bp_param.device != z.device or bp_param.dtype != z.dtype):
            base_act = base_policy(
                z_flat.to(device=bp_param.device, dtype=bp_param.dtype)
            ).to(device=z.device, dtype=z.dtype)
        else:
            base_act = base_policy(z_flat).to(device=z.device, dtype=z.dtype)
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
    return batched_policy_actions(p, latent.unsqueeze(0), spec, base_policy=base_policy).squeeze(0)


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
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray | None]:
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    anchor = world_model.state_delta_anchor
    if (track_delta_spread or require_state_anchor) and anchor is None:
        raise ValueError(
            "world_model.state_delta_anchor is required for state-space descriptors or state-delta uncertainty."
        )

    start_s = start_states.detach()
    if start_s.ndim == 1:
        start_s = start_s.unsqueeze(0)
    if start_s.ndim != 2 or start_s.shape[0] < 1 or start_s.shape[1] != world_model.state_dim:
        raise ValueError(
            f"start_states must have shape [B, {world_model.state_dim}] with B >= 1; got {tuple(start_s.shape)}"
        )

    wm_param = next(world_model.parameters())
    device, dtype = wm_param.device, wm_param.dtype
    start_s = start_s.to(device=device, dtype=dtype)
    params = torch.as_tensor(solutions, device=device, dtype=dtype)
    if params.ndim != 2 or params.shape[0] < 1 or params.shape[1] != policy_spec.param_dim:
        raise ValueError(
            f"solutions must have shape [P, {policy_spec.param_dim}] with P >= 1; got {tuple(params.shape)}"
        )

    p_count = params.shape[0]
    b_count = start_s.shape[0]
    k = world_model.config.ensemble_size
    d_z = world_model.config.latent_dim
    d_a = world_model.action_dim
    discount = world_model.config.gamma if gamma is None else gamma

    # 1. Generate each candidate's canonical H-step action sequence in head-0 latent space so
    # all K ensemble heads evaluate the exact same action sequence (matching calibrator.fit_horizon).
    z_pol = world_model.encode(start_s, detach=True).unsqueeze(0).expand(p_count, b_count, d_z).clone()
    z_cur = world_model.encode_k(start_s, detach=True).unsqueeze(1).expand(k, p_count, b_count, d_z).clone()
    returns = torch.zeros((k, p_count, b_count), device=device, dtype=dtype)

    cur_states = (
        start_s.unsqueeze(0).expand(k, p_count, b_count, world_model.state_dim).clone()
        if anchor is not None
        else None
    )
    delta_spread_acc = (
        torch.zeros((p_count, b_count), device=device, dtype=dtype) if track_delta_spread else None
    )

    traj_steps: list[Tensor] = [cur_states if cur_states is not None else z_cur]
    action_steps: list[Tensor] = []
    factor = 1.0

    for _ in range(horizon):
        act_pb = batched_policy_actions(params, z_pol, policy_spec, base_policy=base_policy)
        z_pol = world_model.step_canonical_latent(z_pol, act_pb)
        act_k = act_pb.unsqueeze(0).expand(k, p_count, b_count, d_a)
        action_steps.append(act_k)

        za = torch.cat([z_cur, act_k], dim=-1)
        returns = returns + factor * world_model.predict_rewards_k(z_cur, act_k)
        z_cur = z_cur + world_model.dynamics_heads(za)

        if cur_states is not None and anchor is not None:
            cur_states = cur_states + anchor.predict_deltas_per_head(cur_states, act_k)
            traj_steps.append(cur_states)
            if track_delta_spread and delta_spread_acc is not None:
                step_spread = (cur_states / anchor.obs_std).std(dim=0, unbiased=False).mean(dim=-1)
                delta_spread_acc = delta_spread_acc + step_spread
        else:
            traj_steps.append(z_cur)

        factor *= discount

    imagined_traj = torch.stack(traj_steps, dim=3)
    imagined_actions = torch.stack(action_steps, dim=3)
    if anchor is None and getattr(descriptor_fn, "requires_state_space", False):
        raise ValueError(
            "descriptor_fn requires state-space rollouts, but world_model.state_delta_anchor is None."
        )
    try:
        desc_raw = descriptor_fn(imagined_traj, imagined_actions).to(device=device, dtype=dtype)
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
        b_hat = desc_per_head.mean(dim=(0, 2))
        sigma_b = desc_per_head.std(dim=0, unbiased=False).mean(dim=1)
    elif desc_raw.ndim == 3:
        if desc_raw.shape[:2] != (p_count, b_count):
            raise ValueError(
                f"3D descriptor_fn output must have leading shape {(p_count, b_count)}; "
                f"got {tuple(desc_raw.shape)}"
            )
        desc_per_head = desc_raw.unsqueeze(0).expand(k, p_count, b_count, -1)
        b_hat = desc_raw.mean(dim=1)
        sigma_b = torch.zeros_like(b_hat)
    else:
        raise ValueError(
            f"descriptor_fn must return shape [K, P, B, D_c] or [P, B, D_c]; got {tuple(desc_raw.shape)}"
        )

    if desc_per_head.shape[-1] != world_model.desc_dim:
        raise ValueError(
            f"descriptor_fn last dim ({desc_per_head.shape[-1]}) != world_model.desc_dim ({world_model.desc_dim})."
        )

    returns = returns + factor * world_model.predict_values_k(z_cur, desc_per_head)

    j_hat_np = returns.mean(dim=(0, 2)).detach().cpu().numpy().astype(np.float64)
    val_spread_np = returns.std(dim=0, unbiased=False).mean(dim=1).detach().cpu().numpy().astype(np.float64)
    dyn_spread_np = (
        (delta_spread_acc / float(horizon)).mean(dim=1).detach().cpu().numpy().astype(np.float64)
        if track_delta_spread and delta_spread_acc is not None
        else None
    )
    b_hat_np = b_hat.detach().cpu().numpy().astype(np.float64)
    sigma_b_np = sigma_b.detach().cpu().numpy().astype(np.float64)
    return j_hat_np, b_hat_np, val_spread_np, sigma_b_np, dyn_spread_np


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
    )
    return j_hat_np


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
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Vectorized GPU H-step K-head rollout returning (J_hat, b_hat, u_cal_H, sigma_b)."""
    if uncertainty_source not in {"value", "state_delta", "max"}:
        raise ValueError("uncertainty_source must be 'value', 'state_delta', or 'max'.")

    j_hat_np, b_hat_np, val_spread_np, sigma_b_np, dyn_spread_np = _rollout_candidates_in_world_model(
        world_model=world_model,
        solutions=solutions,
        start_states=start_states,
        policy_spec=policy_spec,
        horizon=horizon,
        descriptor_fn=descriptor_fn,
        gamma=gamma,
        track_delta_spread=uncertainty_source in {"state_delta", "max"},
        require_state_anchor=require_state_anchor,
        base_policy=base_policy,
    )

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
    if not np.all(finite_mask):
        j_hat_np = np.where(finite_mask, j_hat_np, -1e9)
        b_hat_np = np.where(finite_mask[:, None], b_hat_np, 0.0)
        sigma_b_np = np.where(finite_mask[:, None], sigma_b_np, 0.0)

    return j_hat_np, b_hat_np, u_cal_h, sigma_b_np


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
) -> FloatArray:
    """Evaluate theta=0 inside the world model on start_states to obtain descriptor c_bc."""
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
) -> tuple[UncertaintyCMAMAE, dict[str, Any]]:
    """Run CMA-MAE inside the world model; unpenalized=True runs the DA-QD ablation."""
    effective_cfg = replace(qd_cfg, beta_val=0.0, beta_desc=0.0) if unpenalized else qd_cfg
    u_max = math.inf if unpenalized else calibrator.u_max(horizon)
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
    )
    seed_lcb = score_lcb(seed_j, seed_u, seed_sb, effective_cfg.beta_val, effective_cfg.beta_desc)
    seed_ok = filter_admissible(seed_u, u_max) & np.isfinite(seed_lcb) & (seed_lcb > resolved_threshold_min)
    if np.any(seed_ok):
        qd.archive.add(seed_sols[seed_ok], seed_lcb[seed_ok], seed_b[seed_ok])
        qd.result_archive.add(seed_sols[seed_ok], seed_lcb[seed_ok], seed_b[seed_ok])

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
        "bc_descriptor": [float(x) for x in seed_b[0]],
    }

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
