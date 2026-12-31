"""Residual-adapted uncertainty-penalized MPPI planner and warm-start rollouts."""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from calibqd._runtime import (
    _align_flat_tensor,
    _can_use_cuda_graph,
    _capture_cuda_graph,
    _get_wm_graph_cache,
    _module_device_dtype,
    _module_graph_version,
    _predict_mean_delta,
    _world_model_device_dtype,
)
from calibqd.adapters import ResidualDynamicsAdapter
from calibqd.config import AgentConfig
from calibqd.policy import LatentActor
from calibqd.world_model import ValueEnsemble


def _rollout_warmstart_policy_fast(
    world_model: ValueEnsemble,
    s: Tensor,
    horizon: int,
    *,
    base_policy: nn.Module | None,
    actor: LatentActor | None,
    descriptor: Tensor | None,
    use_base: bool,
    action_scale: float,
    residual_adapter: ResidualDynamicsAdapter | None,
    apply_res: bool,
    call_base_fn: Callable[[Tensor, Tensor | None], Tensor],
    call_actor_fn: Callable[[Tensor, Tensor, Tensor | None], Tensor] | None = None,
) -> Tensor:
    """Closed-loop H-step warmstart rollout with E-02 encode bypass + CUDAGraph on CUDA."""
    wm_device, wm_dtype = _world_model_device_dtype(world_model)
    anchor = world_model.state_delta_anchor
    policy_mod: nn.Module | None = base_policy if use_base else actor
    base_uses_raw = bool(use_base and base_policy is not None and getattr(base_policy, "uses_raw_state", False))

    can_graph = (
        anchor is not None
        and policy_mod is not None
        and _can_use_cuda_graph(wm_device, wm_dtype, world_model, anchor, policy_mod)
        and (
            not apply_res
            or (
                residual_adapter is not None
                and residual_adapter._affine_gain is not None
                and residual_adapter._affine_bias is not None
            )
        )
    )
    if can_graph:
        assert anchor is not None
        actor_base = None if use_base else getattr(actor, "base_policy", None)
        cache = _get_wm_graph_cache(world_model)
        key = (
            "warmstart",
            _module_graph_version(world_model),
            _module_graph_version(policy_mod),
            _module_graph_version(actor_base),
            id(policy_mod),
            id(actor_base),
            use_base,
            base_uses_raw,
            horizon,
            float(action_scale),
            wm_device,
            wm_dtype,
        )
        runner = cache.get(key)
        if runner is not None:
            pol_ref, base_ref = runner[8], runner[9]
            if pol_ref() is not policy_mod or (actor_base is not None and (base_ref is None or base_ref() is not actor_base)):
                cache.pop(key, None)
                runner = None
        if runner is None:
            buf_s = torch.zeros((1, world_model.state_dim), device=wm_device, dtype=wm_dtype)
            buf_desc = torch.zeros((1, world_model.desc_dim), device=wm_device, dtype=wm_dtype)
            buf_g = torch.ones((1, world_model.state_dim), device=wm_device, dtype=wm_dtype)
            buf_b = torch.zeros((1, world_model.state_dim), device=wm_device, dtype=wm_dtype)
            buf_actions = torch.zeros((horizon, world_model.action_dim), device=wm_device, dtype=wm_dtype)
            const_ones_g = torch.ones((1, world_model.state_dim), device=wm_device, dtype=wm_dtype)
            const_zeros_b = torch.zeros((1, world_model.state_dim), device=wm_device, dtype=wm_dtype)

            def _body() -> None:
                cur_s = buf_s
                for step_i in range(horizon):
                    if use_base:
                        assert base_policy is not None
                        if base_uses_raw:
                            act = torch.clamp(base_policy(cur_s, state=cur_s), -action_scale, action_scale)
                        else:
                            cur_z = world_model.encode(cur_s, detach=True)
                            act = torch.clamp(base_policy(cur_z), -action_scale, action_scale)
                    else:
                        assert actor is not None
                        cur_z = world_model.encode(cur_s, detach=True)
                        act = actor(cur_z, buf_desc, state=cur_s)
                    buf_actions[step_i].copy_(act.squeeze(0))
                    nom_d = _predict_mean_delta(anchor, cur_s, act)
                    cur_s = cur_s + (buf_g * nom_d + buf_b)

            graph = _capture_cuda_graph(wm_device, _body)
            pol_ref = weakref.ref(policy_mod)
            base_ref = None if actor_base is None else weakref.ref(actor_base)
            runner = (
                graph,
                buf_s,
                buf_desc,
                buf_g,
                buf_b,
                buf_actions,
                const_ones_g,
                const_zeros_b,
                pol_ref,
                base_ref,
            )
            cache[key] = runner
            weakref.finalize(policy_mod, cache.pop, key, None)
            if actor_base is not None and actor_base is not policy_mod:
                weakref.finalize(actor_base, cache.pop, key, None)

        graph, buf_s, buf_desc, buf_g, buf_b, buf_actions, const_ones_g, const_zeros_b, _, _ = runner
        buf_s[0].copy_(s)
        if not use_base and descriptor is not None:
            buf_desc[0].copy_(descriptor)
        if apply_res and residual_adapter is not None and residual_adapter._affine_gain is not None and residual_adapter._affine_bias is not None:
            buf_g[0].copy_(residual_adapter._affine_gain)
            buf_b[0].copy_(residual_adapter._affine_bias)
        else:
            buf_g.copy_(const_ones_g)
            buf_b.copy_(const_zeros_b)
        graph.replay()
        return buf_actions.clone()

    warm_actions: list[Tensor] = []
    desc_1 = None if descriptor is None else descriptor.reshape(1, -1)
    if anchor is not None:
        cur_s = s.reshape(1, -1)
        a_dev, a_dt = _module_device_dtype(anchor)
        for _ in range(horizon):
            if use_base:
                if base_uses_raw:
                    act = call_base_fn(cur_s, cur_s)
                else:
                    cur_z = world_model.encode(cur_s, detach=True)
                    act = call_base_fn(cur_z, cur_s)
            else:
                assert call_actor_fn is not None
                assert desc_1 is not None
                cur_z = world_model.encode(cur_s, detach=True)
                act = call_actor_fn(cur_z, desc_1, cur_s)
            warm_actions.append(act.squeeze(0))
            s_a = cur_s if (a_dev is None or (cur_s.device == a_dev and cur_s.dtype == a_dt)) else cur_s.to(device=a_dev, dtype=a_dt)
            act_a = act if (a_dev is None or (act.device == a_dev and act.dtype == a_dt)) else act.to(device=a_dev, dtype=a_dt)
            nom_delta = _predict_mean_delta(anchor, s_a, act_a)
            if nom_delta.device != wm_device or nom_delta.dtype != wm_dtype:
                nom_delta = nom_delta.to(device=wm_device, dtype=wm_dtype)
            if apply_res and residual_adapter is not None:
                nom_delta = residual_adapter.apply_dynamics_correction(nom_delta, cur_s, act)
            cur_s = cur_s + nom_delta
    else:
        cur_s_0 = s.reshape(1, -1)
        cur_z = world_model.encode(cur_s_0, detach=True)
        for step in range(horizon):
            step_s = cur_s_0 if step == 0 else None
            if use_base:
                act = call_base_fn(cur_z, step_s)
            else:
                assert call_actor_fn is not None
                assert desc_1 is not None
                act = call_actor_fn(cur_z, desc_1, step_s)
            warm_actions.append(act.squeeze(0))
            cur_z = world_model.step_canonical_latent(cur_z, act)
    return torch.stack(warm_actions, dim=0)


def _get_score_mppi_graph_runner(
    world_model: ValueEnsemble,
    samples: int,
    horizon: int,
    gamma_f: float,
    wm_device: torch.device,
    wm_dtype: torch.dtype,
) -> tuple[Any, ...]:
    """Return cached exact-order CUDAGraph runner for score_mppi_batch."""
    anchor = world_model.state_delta_anchor
    assert anchor is not None
    cache = _get_wm_graph_cache(world_model)
    key = ("score_mppi", _module_graph_version(world_model), samples, horizon, gamma_f, wm_device, wm_dtype)
    runner = cache.get(key)
    if runner is not None:
        return runner

    k = world_model.config.ensemble_size
    buf_s = torch.zeros((world_model.state_dim,), device=wm_device, dtype=wm_dtype)
    buf_actions = torch.zeros((samples, horizon, world_model.action_dim), device=wm_device, dtype=wm_dtype)
    buf_desc = torch.zeros((samples, world_model.desc_dim), device=wm_device, dtype=wm_dtype)
    buf_prior = torch.zeros((horizon, world_model.action_dim), device=wm_device, dtype=wm_dtype)
    buf_g = torch.ones((world_model.state_dim,), device=wm_device, dtype=wm_dtype)
    buf_b = torch.zeros((world_model.state_dim,), device=wm_device, dtype=wm_dtype)
    buf_scalars = torch.zeros((3,), device=wm_device, dtype=wm_dtype)  # [pw, beta, lam_v]
    buf_scores = torch.zeros((samples,), device=wm_device, dtype=wm_dtype)
    const_ones_g = torch.ones((world_model.state_dim,), device=wm_device, dtype=wm_dtype)
    const_zeros_b = torch.zeros((world_model.state_dim,), device=wm_device, dtype=wm_dtype)
    const_zeros_prior = torch.zeros((horizon, world_model.action_dim), device=wm_device, dtype=wm_dtype)

    buf_pw = buf_scalars[0]
    buf_beta = buf_scalars[1]
    buf_lam_v = buf_scalars[2]

    def _body() -> None:
        cur_s_k = buf_s.view(1, 1, -1).expand(k, samples, -1)
        factor = 1.0
        head_returns: Tensor | None = None
        for step in range(horizon):
            act_t = buf_actions[:, step, :]
            act_k = act_t.unsqueeze(0).expand(k, -1, -1)
            z_k = world_model.encode(cur_s_k, detach=True)
            step_r = world_model.predict_rewards_k(z_k, act_k)
            head_returns = step_r if step == 0 else (head_returns + factor * step_r)  # type: ignore[operator]
            deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
            cur_s_k = cur_s_k + (buf_g * deltas_k + buf_b)
            factor *= gamma_f
        assert head_returns is not None
        final_z_k = world_model.encode(cur_s_k, detach=True)
        desc_k = buf_desc.unsqueeze(0).expand(k, -1, -1)
        head_returns = head_returns + (factor * buf_lam_v) * world_model.predict_values_k(final_z_k, desc_k)
        mean_ret = head_returns.mean(dim=0)
        spread = head_returns.std(dim=0, unbiased=False)
        prior_pen = buf_pw * ((buf_actions - buf_prior.unsqueeze(0)) ** 2).sum(dim=(1, 2))
        buf_scores.copy_(mean_ret - buf_beta * spread - prior_pen)

    graph = _capture_cuda_graph(wm_device, _body)
    runner = (
        graph,
        buf_s,
        buf_actions,
        buf_desc,
        buf_prior,
        buf_g,
        buf_b,
        buf_scalars,
        buf_scores,
        const_ones_g,
        const_zeros_b,
        const_zeros_prior,
    )
    cache[key] = runner
    return runner


@torch.no_grad()
def _get_mppi_step_graph_runner(
    world_model: ValueEnsemble,
    samples: int,
    horizon: int,
    gamma_f: float,
    wm_device: torch.device,
    wm_dtype: torch.dtype,
    *,
    include_prior_sample: bool = False,
    decouple_temp_from_prior: bool = False,
    mlp_hidden_dim: int | None = None,
) -> tuple[Any, ...]:
    """Return cached exact-order CUDAGraph runner for one full MPPI iteration (noise sampled outside)."""
    anchor = world_model.state_delta_anchor
    assert anchor is not None
    cache = _get_wm_graph_cache(world_model)
    key = (
        "mppi_step",
        _module_graph_version(world_model),
        samples,
        horizon,
        gamma_f,
        wm_device,
        wm_dtype,
        bool(include_prior_sample),
        bool(decouple_temp_from_prior),
        mlp_hidden_dim,
    )
    runner = cache.get(key)
    if runner is not None:
        return runner

    k = world_model.config.ensemble_size
    ds = world_model.state_dim
    da = world_model.action_dim
    buf_s = torch.zeros((ds,), device=wm_device, dtype=wm_dtype)
    buf_desc = torch.zeros((world_model.desc_dim,), device=wm_device, dtype=wm_dtype)
    buf_mean = torch.zeros((horizon, da), device=wm_device, dtype=wm_dtype)
    buf_std = torch.full((horizon, da), 0.5, device=wm_device, dtype=wm_dtype)
    buf_noise = torch.zeros((samples, horizon, da), device=wm_device, dtype=wm_dtype)
    buf_prior = torch.zeros((horizon, da), device=wm_device, dtype=wm_dtype)
    buf_g = torch.ones((ds,), device=wm_device, dtype=wm_dtype)
    buf_b = torch.zeros((ds,), device=wm_device, dtype=wm_dtype)
    # [scale, pw, beta, lam_v, mppi_temp, min_std, max_std]
    buf_scalars = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.5, 0.05, 1.0], device=wm_device, dtype=wm_dtype)
    cpu_scalars = torch.zeros((7,), dtype=wm_dtype)
    const_neg_inf = torch.full((samples,), -1e9, device=wm_device, dtype=wm_dtype)
    const_one = torch.ones((), device=wm_device, dtype=wm_dtype)
    const_ones_g = torch.ones((ds,), device=wm_device, dtype=wm_dtype)
    const_zeros_b = torch.zeros((ds,), device=wm_device, dtype=wm_dtype)
    const_zeros_prior = torch.zeros((horizon, da), device=wm_device, dtype=wm_dtype)

    mlp_bufs: tuple[Tensor, ...] | None = None
    if mlp_hidden_dim is not None:
        h_m = int(mlp_hidden_dim)
        in_m = ds + da
        mlp_bufs = (
            torch.zeros((h_m, in_m), device=wm_device, dtype=wm_dtype),  # w1
            torch.zeros((h_m,), device=wm_device, dtype=wm_dtype),  # b1
            torch.zeros((ds, h_m), device=wm_device, dtype=wm_dtype),  # w2
            torch.zeros((ds,), device=wm_device, dtype=wm_dtype),  # b2
            torch.zeros((in_m,), device=wm_device, dtype=wm_dtype),  # in_mean
            torch.ones((in_m,), device=wm_device, dtype=wm_dtype),  # in_std
            torch.ones((ds,), device=wm_device, dtype=wm_dtype),  # out_scale
            torch.ones((ds,), device=wm_device, dtype=wm_dtype),  # clip_half
        )

    buf_scale = buf_scalars[0]
    buf_pw = buf_scalars[1]
    buf_beta = buf_scalars[2]
    buf_lam_v = buf_scalars[3]
    buf_mppi_temp = buf_scalars[4]
    buf_min_std = buf_scalars[5]
    buf_max_std = buf_scalars[6]

    def _body() -> None:
        actions = torch.clamp(buf_mean.unsqueeze(0) + buf_std.unsqueeze(0) * buf_noise, -buf_scale, buf_scale)
        if include_prior_sample and samples >= 1:
            actions = actions.clone()
            actions[0] = torch.clamp(buf_prior, -buf_scale, buf_scale)
        cur_s_k = buf_s.view(1, 1, -1).expand(k, samples, -1)
        z0 = world_model.encode(buf_s.view(1, -1), detach=True).view(1, 1, -1).expand(k, samples, -1)
        factor = 1.0
        head_returns: Tensor | None = None
        for step in range(horizon):
            act_t = actions[:, step, :]
            act_k = act_t.unsqueeze(0).expand(k, -1, -1)
            z_k = z0 if step == 0 else world_model.encode(cur_s_k, detach=True)
            step_r = world_model.predict_rewards_k(z_k, act_k)
            head_returns = step_r if step == 0 else (head_returns + factor * step_r)  # type: ignore[operator]
            deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
            if mlp_bufs is not None:
                w1, b1, w2, b2, in_mean, in_std, out_scale, clip_half = mlp_bufs
                x_raw = torch.cat([cur_s_k, act_k], dim=-1)
                x_norm = torch.clamp((x_raw - in_mean) / in_std, -10.0, 10.0)
                corr = torch.clamp(F.linear(F.silu(F.linear(x_norm, w1, b1)), w2, b2) * out_scale, -clip_half, clip_half)
                cur_s_k = cur_s_k + deltas_k + corr
            else:
                cur_s_k = cur_s_k + (buf_g * deltas_k + buf_b)
            factor *= gamma_f
        assert head_returns is not None
        final_z_k = world_model.encode(cur_s_k, detach=True)
        desc_k = buf_desc.view(1, 1, -1).expand(k, samples, -1)
        head_returns = head_returns + (factor * buf_lam_v) * world_model.predict_values_k(final_z_k, desc_k)
        mean_ret = head_returns.mean(dim=0)
        spread = head_returns.std(dim=0, unbiased=False)
        val_scores = mean_ret - buf_beta * spread
        prior_pen = buf_pw * ((actions - buf_prior.unsqueeze(0)) ** 2).sum(dim=(1, 2))
        scores = val_scores - prior_pen
        safe_scores = torch.where(torch.isfinite(scores), scores, const_neg_inf)
        if decouple_temp_from_prior:
            safe_val = torch.where(torch.isfinite(val_scores), val_scores, const_neg_inf)
            temp_std = safe_val.std(unbiased=False)
        else:
            temp_std = safe_scores.std(unbiased=False)
        temp = buf_mppi_temp * torch.maximum(temp_std, const_one)
        weights = torch.softmax((safe_scores - safe_scores.max()) / temp, dim=0)
        new_mean = torch.einsum("n,nha->ha", weights, actions)
        var = torch.einsum("n,nha->ha", weights, (actions - new_mean.unsqueeze(0)) ** 2)
        new_std = torch.clamp(torch.sqrt(var + (1e-4 * buf_scale * buf_scale)), buf_min_std, buf_max_std)
        buf_mean.copy_(new_mean)
        buf_std.copy_(new_std)

    graph = _capture_cuda_graph(wm_device, _body)
    runner = (
        graph,
        buf_s,
        buf_desc,
        buf_mean,
        buf_std,
        buf_noise,
        buf_prior,
        buf_g,
        buf_b,
        buf_scalars,
        cpu_scalars,
        mlp_bufs,
        const_ones_g,
        const_zeros_b,
        const_zeros_prior,
        const_neg_inf,
        const_one,
    )
    cache[key] = runner
    return runner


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
    action_prior: Tensor | None = None,
    action_prior_weight: float | None = None,
    constraint_upper: Tensor | None = None,
    tensor_descriptor_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    constraint_penalty: float | None = None,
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
    actions_aligned = (
        actions if (actions.device == wm_device and actions.dtype == wm_dtype) else actions.to(device=wm_device, dtype=wm_dtype)
    )
    desc_aligned = (
        desc_batch if (desc_batch.device == wm_device and desc_batch.dtype == wm_dtype) else desc_batch.to(device=wm_device, dtype=wm_dtype)
    )

    pw = float(config.mppi_action_prior_weight) if action_prior_weight is None else float(action_prior_weight)
    prior_aligned: Tensor | None = None
    if action_prior is not None and pw > 0.0:
        if action_prior.shape != (horizon, world_model.action_dim):
            raise ValueError(
                f"action_prior must have shape [{horizon}, {world_model.action_dim}]; "
                f"got {tuple(action_prior.shape)}."
            )
        prior_aligned = action_prior.detach().to(device=wm_device, dtype=wm_dtype)

    beta = config.mppi_beta_uncertainty if beta_uncertainty is None else float(beta_uncertainty)
    if adapted and residual_adapter is not None and residual_adapter._dirty:
        residual_adapter.fit()
    # Scalar reward offset delta_r cancels identically in MPPI softmax and std; retain delta_r solely for adapted TD monitoring.
    lambda_v = 1.0
    if adapted and residual_adapter is not None:
        delta_std = (
            world_model.state_delta_anchor.delta_std
            if world_model.state_delta_anchor is not None
            else None
        )
        norm_drift = residual_adapter.normalized_drift(delta_std=delta_std)
        lambda_v = max(float(config.mppi_value_discount_under_shift), 1.0 / (1.0 + norm_drift))

    anchor = world_model.state_delta_anchor
    c_upper_t: Tensor | None = None
    c_pen = (
        float(config.mppi_constraint_penalty)
        if constraint_penalty is None
        else float(constraint_penalty)
    )
    if constraint_upper is not None and tensor_descriptor_fn is not None and c_pen > 0.0:
        c_tmp = constraint_upper.detach().to(device=wm_device, dtype=wm_dtype).reshape(-1)
        if c_tmp.numel() != world_model.desc_dim:
            raise ValueError(
                f"constraint_upper must have {world_model.desc_dim} entries; got {c_tmp.numel()}."
            )
        if bool(torch.any(torch.isfinite(c_tmp)).item()):
            c_upper_t = c_tmp

    use_affine_graph = (
        anchor is not None
        and c_upper_t is None
        and _can_use_cuda_graph(wm_device, wm_dtype, world_model, anchor)
        and (
            not adapted
            or (
                residual_adapter is not None
                and residual_adapter._affine_gain is not None
                and residual_adapter._affine_bias is not None
            )
        )
    )
    if use_affine_graph:
        (
            graph,
            buf_s,
            buf_actions,
            buf_desc,
            buf_prior,
            buf_g,
            buf_b,
            buf_scalars,
            buf_scores,
            const_ones_g,
            const_zeros_b,
            const_zeros_prior,
        ) = _get_score_mppi_graph_runner(
            world_model, samples, horizon, float(config.gamma), wm_device, wm_dtype
        )
        buf_s.copy_(s)
        buf_actions.copy_(actions_aligned)
        buf_desc.copy_(desc_aligned)
        if prior_aligned is not None:
            buf_prior.copy_(prior_aligned)
            eff_pw = pw
        else:
            buf_prior.copy_(const_zeros_prior)
            eff_pw = 0.0
        if adapted and residual_adapter is not None and residual_adapter._affine_gain is not None and residual_adapter._affine_bias is not None:
            buf_g.copy_(residual_adapter._affine_gain)
            buf_b.copy_(residual_adapter._affine_bias)
        else:
            buf_g.copy_(const_ones_g)
            buf_b.copy_(const_zeros_b)
        buf_scalars.copy_(torch.tensor([eff_pw, beta, lambda_v], dtype=wm_dtype))
        graph.replay()
        return buf_scores.clone()

    prior_penalty: Tensor | None = None
    if prior_aligned is not None:
        prior_penalty = pw * ((actions_aligned - prior_aligned.unsqueeze(0)) ** 2).sum(dim=(1, 2))

    if anchor is not None:
        k = world_model.config.ensemble_size
        s0_expand = s.view(1, 1, -1).expand(k, samples, -1)
        cur_s_k = s0_expand
        s_next_steps: list[Tensor] = []
        for step in range(horizon):
            act_k = actions_aligned[:, step, :].unsqueeze(0).expand(k, -1, -1)
            deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
            if adapted and residual_adapter is not None:
                cur_s_k = cur_s_k + residual_adapter.apply_dynamics_correction(deltas_k, cur_s_k, act_k)
            else:
                cur_s_k = cur_s_k + deltas_k
            s_next_steps.append(cur_s_k)

        # Single contiguous [K, N, H+1, Ds] stack avoids duplicate cat+transpose copies when constrained.
        z0 = world_model.encode(s.view(1, -1), detach=True).view(1, 1, 1, -1).expand(k, samples, 1, -1)
        if c_upper_t is not None and tensor_descriptor_fn is not None:
            s_traj = torch.stack([s0_expand, *s_next_steps], dim=2)  # [K, N, H+1, Ds]
            s_rest = s_traj[:, :, 1:, :]
        else:
            s_traj = None
            s_rest = torch.stack(s_next_steps, dim=2)  # [K, N, H, Ds]
        z_rest = world_model.encode(s_rest, detach=True)
        z_prev = torch.cat([z0, z_rest[:, :, :-1, :]], dim=2) if horizon > 1 else z0
        act_all = actions_aligned.unsqueeze(0).expand(k, samples, horizon, -1)
        rewards_all = world_model.predict_rewards_k(z_prev, act_all)
        discounts = (
            world_model._get_discounts(horizon, float(config.gamma), wm_device, wm_dtype)
            if hasattr(world_model, "_get_discounts")
            else torch.pow(
                torch.full((horizon,), float(config.gamma), device=wm_device, dtype=wm_dtype),
                torch.arange(horizon, device=wm_device, dtype=wm_dtype),
            )
        )
        head_returns = torch.sum(rewards_all * discounts.view(1, 1, horizon), dim=2)
        if lambda_v != 0.0:
            desc_k = desc_aligned.unsqueeze(0).expand(k, -1, -1)
            head_returns = head_returns + ((float(config.gamma) ** horizon) * lambda_v) * world_model.predict_values_k(
                z_rest[:, :, -1, :], desc_k
            )
        mean_ret = head_returns.mean(dim=0)
        spread = head_returns.std(dim=0, unbiased=False)
        scores = mean_ret - beta * spread
        if s_traj is not None and c_upper_t is not None and tensor_descriptor_fn is not None:
            d_k = tensor_descriptor_fn(s_traj, act_all)  # [K, N, Dc]
            d_cons = d_k.mean(dim=0) + d_k.std(dim=0, unbiased=False)
            finite_c = torch.isfinite(c_upper_t)
            safe_c = torch.where(finite_c, c_upper_t, torch.zeros_like(c_upper_t))
            viol = torch.where(
                finite_c.unsqueeze(0),
                torch.clamp(d_cons - safe_c.unsqueeze(0), min=0.0),
                torch.zeros_like(d_cons),
            )
            scores = scores - c_pen * (viol.sum(dim=-1) + (viol ** 2).sum(dim=-1))
        return scores - prior_penalty if prior_penalty is not None else scores

    stats = world_model.rollout_return_stats(
        s.unsqueeze(0).expand(samples, -1), actions_aligned, desc_aligned, gamma=config.gamma
    )
    head_returns = stats.head_returns
    if adapted and residual_adapter is not None and lambda_v < 1.0:
        k = world_model.config.ensemble_size
        desc_k = desc_aligned.unsqueeze(0).expand(k, -1, -1)
        v_end_k = world_model.predict_values_k(stats.final_latents, desc_k)
        head_returns = head_returns - (1.0 - lambda_v) * (config.gamma ** horizon) * v_end_k
    scores = head_returns.mean(dim=0) - beta * head_returns.std(dim=0, unbiased=False)
    return scores - prior_penalty if prior_penalty is not None else scores


@torch.no_grad()
def run_mppi_plan_with_mean(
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
    action_prior: Tensor | None = None,
    action_prior_weight: float | None = None,
    noise_sigma: float | None = None,
    constraint_upper: Tensor | None = None,
    tensor_descriptor_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    constraint_penalty: float | None = None,
) -> tuple[Tensor, bool, Tensor]:
    """Run uncertainty-penalized MPPI and return (first_action, adapted, full_mean_plan)."""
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
        sigma = float(config.mppi_noise_sigma) if noise_sigma is None else float(noise_sigma)
        if not math.isfinite(sigma) or sigma <= 0.0:
            raise ValueError(f"noise_sigma must be finite and positive; got {sigma}.")
        std = torch.full((horizon, act_dim), sigma * scale, device=device, dtype=dtype)
    else:
        mean = torch.zeros((horizon, act_dim), device=device, dtype=dtype)
        std = torch.full((horizon, act_dim), 0.5 * scale, device=device, dtype=dtype)
    min_std = 0.05 * scale
    max_std = 1.0 * scale

    anchor = world_model.state_delta_anchor
    pw = float(config.mppi_action_prior_weight) if action_prior_weight is None else float(action_prior_weight)
    prior_aligned: Tensor | None = None
    if action_prior is not None and (pw > 0.0 or config.mppi_include_prior_sample):
        if action_prior.shape != (horizon, act_dim):
            raise ValueError(
                f"action_prior must have shape [{horizon}, {act_dim}]; got {tuple(action_prior.shape)}."
            )
        prior_aligned = action_prior.detach().to(device=device, dtype=dtype)

    mlp_src = (
        residual_adapter.static_mlp_buffers()
        if (adapted and residual_adapter is not None and hasattr(residual_adapter, "static_mlp_buffers"))
        else None
    )
    affine_ready = (
        adapted
        and residual_adapter is not None
        and residual_adapter._affine_gain is not None
        and residual_adapter._affine_bias is not None
    )
    has_constraint = (
        constraint_upper is not None
        and tensor_descriptor_fn is not None
        and bool(torch.any(torch.isfinite(constraint_upper)).item())
    )
    use_step_graph = (
        anchor is not None
        and not has_constraint
        and _can_use_cuda_graph(device, dtype, world_model, anchor)
        and (not adapted or affine_ready or mlp_src is not None)
    )
    include_prior = bool(config.mppi_include_prior_sample and prior_aligned is not None)
    decouple_temp = bool(config.mppi_decouple_temp_from_prior)
    if use_step_graph:
        beta = config.mppi_beta_uncertainty if beta_uncertainty is None else float(beta_uncertainty)
        lambda_v = 1.0
        if adapted and residual_adapter is not None:
            delta_std = anchor.delta_std if anchor is not None else None
            norm_drift = residual_adapter.normalized_drift(delta_std=delta_std)
            lambda_v = max(float(config.mppi_value_discount_under_shift), 1.0 / (1.0 + norm_drift))

        mlp_hdim = int(mlp_src[0].shape[0]) if mlp_src is not None else None
        (
            graph,
            buf_s,
            buf_desc,
            buf_mean,
            buf_std,
            buf_noise,
            buf_prior,
            buf_g,
            buf_b,
            buf_scalars,
            cpu_scalars,
            mlp_bufs,
            const_ones_g,
            const_zeros_b,
            const_zeros_prior,
            _keep_neg_inf,
            _keep_one,
        ) = _get_mppi_step_graph_runner(
            world_model,
            samples,
            horizon,
            float(config.gamma),
            device,
            dtype,
            include_prior_sample=include_prior,
            decouple_temp_from_prior=decouple_temp,
            mlp_hidden_dim=mlp_hdim,
        )

        buf_s.copy_(s)
        buf_desc.copy_(d)
        buf_mean.copy_(mean)
        buf_std.copy_(std)
        if prior_aligned is not None:
            buf_prior.copy_(prior_aligned)
            eff_pw = pw
        else:
            buf_prior.copy_(const_zeros_prior)
            eff_pw = 0.0
        if mlp_src is not None and mlp_bufs is not None:
            for dst_b, src_b in zip(mlp_bufs, mlp_src, strict=True):
                dst_b.copy_(src_b)
        elif affine_ready and residual_adapter is not None:
            assert residual_adapter._affine_gain is not None
            assert residual_adapter._affine_bias is not None
            buf_g.copy_(residual_adapter._affine_gain)
            buf_b.copy_(residual_adapter._affine_bias)
        else:
            buf_g.copy_(const_ones_g)
            buf_b.copy_(const_zeros_b)
        cpu_scalars[0] = scale
        cpu_scalars[1] = eff_pw
        cpu_scalars[2] = beta
        cpu_scalars[3] = lambda_v
        cpu_scalars[4] = float(config.mppi_temperature)
        cpu_scalars[5] = min_std
        cpu_scalars[6] = max_std
        buf_scalars.copy_(cpu_scalars)
        for _ in range(config.mppi_iterations):
            # Keep RNG draw strictly outside CUDAGraph so Philox stream order is 100% bit-exact.
            buf_noise.copy_(torch.randn((samples, horizon, act_dim), device=device, dtype=dtype))
            graph.replay()
        final_mean = buf_mean.clone()
        return final_mean[0], adapted, final_mean

    desc_batch = d.unsqueeze(0).expand(samples, -1)
    n_iters = config.mppi_iterations
    const_one = torch.ones((), device=device, dtype=dtype)
    for it in range(n_iters):
        noise = torch.randn((samples, horizon, act_dim), device=device, dtype=dtype)
        actions = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * noise, -scale, scale)
        if include_prior and prior_aligned is not None and samples >= 1:
            actions[0] = torch.clamp(prior_aligned, -scale, scale)
        raw_scores = score_mppi_batch(
            world_model=world_model,
            state=s,
            actions=actions,
            desc_batch=desc_batch,
            config=config,
            residual_adapter=residual_adapter,
            adapted=adapted,
            beta_uncertainty=beta_uncertainty,
            action_prior=None if decouple_temp else action_prior,
            action_prior_weight=0.0 if decouple_temp else action_prior_weight,
            constraint_upper=constraint_upper,
            tensor_descriptor_fn=tensor_descriptor_fn,
            constraint_penalty=constraint_penalty,
        )
        if decouple_temp and prior_aligned is not None and pw > 0.0:
            prior_pen = pw * ((actions - prior_aligned.unsqueeze(0)) ** 2).sum(dim=(1, 2))
            scores = raw_scores - prior_pen
            safe_val = torch.where(torch.isfinite(raw_scores), raw_scores, torch.full_like(raw_scores, -1e9))
            safe_scores = torch.where(torch.isfinite(scores), scores, torch.full_like(scores, -1e9))
            temp = float(config.mppi_temperature) * torch.maximum(safe_val.std(unbiased=False), const_one)
        else:
            safe_scores = torch.where(
                torch.isfinite(raw_scores),
                raw_scores,
                torch.full_like(raw_scores, -1e9),
            )
            temp = float(config.mppi_temperature) * torch.maximum(safe_scores.std(unbiased=False), const_one)
        weights = torch.softmax((safe_scores - safe_scores.max()) / temp, dim=0)
        mean = torch.einsum("n,nha->ha", weights, actions)
        if it + 1 < n_iters:
            var = torch.einsum("n,nha->ha", weights, (actions - mean.unsqueeze(0)) ** 2)
            std = torch.clamp(torch.sqrt(var + (1e-4 * scale * scale)), min_std, max_std)

    return mean[0], adapted, mean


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
    action_prior: Tensor | None = None,
    action_prior_weight: float | None = None,
    noise_sigma: float | None = None,
    constraint_upper: Tensor | None = None,
    tensor_descriptor_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    constraint_penalty: float | None = None,
) -> tuple[Tensor, bool]:
    """Run uncertainty-penalized MPPI with optional rolling ridge dynamics adaptation."""
    action, adapted, _ = run_mppi_plan_with_mean(
        world_model=world_model,
        state=state,
        descriptor=descriptor,
        config=config,
        residual_adapter=residual_adapter,
        adapt_residual=adapt_residual,
        beta_uncertainty=beta_uncertainty,
        action_scale=action_scale,
        init_mean=init_mean,
        action_prior=action_prior,
        action_prior_weight=action_prior_weight,
        noise_sigma=noise_sigma,
        constraint_upper=constraint_upper,
        tensor_descriptor_fn=tensor_descriptor_fn,
        constraint_penalty=constraint_penalty,
    )
    return action, adapted
