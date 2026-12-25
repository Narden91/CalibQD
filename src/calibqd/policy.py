"""Offline BC base policy, single descriptor-conditioned latent System 1 actor, and archive distillation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor

from calibqd.config import TrainConfig
from calibqd.qd import PolicySpec
from calibqd.world_model import ValueEnsemble, _build_mlp, cuda_graph_capture_guard, set_seed


class BaseBCPolicy(nn.Module):
    """Offline behavior-cloning base policy pi_BC(a | z) or pi_BC(a | s) anchoring residual QD skills."""

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        action_scale: float = 1.0,
        *,
        state_dim: int | None = None,
        obs_mean: Tensor | None = None,
        obs_std: Tensor | None = None,
    ) -> None:
        super().__init__()
        self._graph_version: int = 0
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.action_scale = action_scale
        self.net = _build_mlp(latent_dim, hidden_dim, action_dim)
        if state_dim is None:
            self.state_dim: int | None = None
            self.uses_raw_state = False
            self.state_net: nn.Sequential | None = None
        else:
            if state_dim < 1:
                raise ValueError(f"state_dim must be >= 1; got {state_dim}.")
            self.state_dim = int(state_dim)
            self.uses_raw_state = True
            mean_t = (
                torch.zeros(self.state_dim, dtype=torch.float32)
                if obs_mean is None
                else obs_mean.detach().to(dtype=torch.float32).reshape(self.state_dim).clone()
            )
            std_t = (
                torch.ones(self.state_dim, dtype=torch.float32)
                if obs_std is None
                else torch.clamp(
                    obs_std.detach().to(dtype=torch.float32).reshape(self.state_dim), min=1e-6
                ).clone()
            )
            self.register_buffer("obs_mean", mean_t)
            self.register_buffer("obs_std", std_t)
            self.state_net = _build_mlp(self.state_dim, hidden_dim, action_dim)

    def train(self, mode: bool = True) -> BaseBCPolicy:
        if mode or self.training:
            self._graph_version += 1
        return super().train(mode)

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        self._graph_version += 1
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _apply(self, fn: Any, recurse: bool = True) -> BaseBCPolicy:
        if hasattr(self, "_graph_version"):
            self._graph_version += 1
        return super()._apply(fn, recurse=recurse)

    def forward(self, latent: Tensor, state: Tensor | None = None) -> Tensor:
        if self.uses_raw_state and state is not None and self.state_net is not None:
            obs_mean = self.obs_mean
            obs_std = self.obs_std
            assert isinstance(obs_mean, Tensor)
            assert isinstance(obs_std, Tensor)
            s = state.detach().to(device=obs_mean.device, dtype=obs_mean.dtype)
            s_norm = (s - obs_mean) / obs_std
            return torch.tanh(self.state_net(s_norm)) * self.action_scale
        return torch.tanh(self.net(latent.detach())) * self.action_scale


class LatentActor(nn.Module):
    """Fast (< 2 ms) System 1 policy pi_psi(a | z, c), optionally residual over a frozen BC base."""

    def __init__(
        self,
        latent_dim: int,
        desc_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        action_scale: float = 1.0,
        base_policy: nn.Module | None = None,
        residual_scale: float = 0.75,
    ) -> None:
        super().__init__()
        self._graph_version: int = 0
        self.latent_dim = latent_dim
        self.desc_dim = desc_dim
        self.action_dim = action_dim
        self.action_scale = action_scale
        self.residual_scale = float(residual_scale)
        desc_embed_dim = 32
        self.desc_embed = nn.Sequential(
            nn.Linear(desc_dim, desc_embed_dim),
            nn.LayerNorm(desc_embed_dim),
            nn.SiLU(),
            nn.Linear(desc_embed_dim, desc_embed_dim),
            nn.LayerNorm(desc_embed_dim),
            nn.SiLU(),
        )
        self.net = _build_mlp(latent_dim + desc_embed_dim, hidden_dim, action_dim)
        self.base_policy = base_policy
        if self.base_policy is not None:
            for param in self.base_policy.parameters():
                param.requires_grad_(False)
            self.base_policy.eval()
            # Start residual distillation near zero so System 1 inherits base_policy immediately.
            last = self.net[-1]
            if isinstance(last, nn.Linear):
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)

    def train(self, mode: bool = True) -> LatentActor:
        if mode or self.training:
            self._graph_version += 1
        return super().train(mode)

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        self._graph_version += 1
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _apply(self, fn: Any, recurse: bool = True) -> LatentActor:
        if hasattr(self, "_graph_version"):
            self._graph_version += 1
        return super()._apply(fn, recurse=recurse)

    def forward_with_desc_embed(
        self,
        latent: Tensor,
        desc_emb: Tensor,
        state: Tensor | None = None,
        base_action: Tensor | None = None,
    ) -> Tensor:
        """Forward pass using precomputed desc_embed(descriptor) and optional precomputed base_action."""
        # Stop gradients through encoder latents so actor updates never corrupt world-model geometry.
        z_det = latent.detach()
        zc = torch.cat([z_det, desc_emb], dim=-1)
        delta = torch.tanh(self.net(zc))
        if self.base_policy is not None:
            if base_action is not None:
                base_act = base_action.detach()
                if base_act.device != z_det.device or base_act.dtype != z_det.dtype:
                    base_act = base_act.to(device=z_det.device, dtype=z_det.dtype)
            else:
                with torch.no_grad():
                    bp_ref = next(self.base_policy.parameters(), None)
                    if bp_ref is None:
                        bp_ref = next(self.base_policy.buffers(), None)
                    z_bp = (
                        z_det.to(device=bp_ref.device, dtype=bp_ref.dtype)
                        if bp_ref is not None and (bp_ref.device != z_det.device or bp_ref.dtype != z_det.dtype)
                        else z_det
                    )
                    if state is not None and getattr(self.base_policy, "uses_raw_state", False):
                        s_bp = (
                            state.detach().to(device=bp_ref.device, dtype=bp_ref.dtype)
                            if bp_ref is not None and (bp_ref.device != state.device or bp_ref.dtype != state.dtype)
                            else state.detach()
                        )
                        base_act = self.base_policy(z_bp, state=s_bp)
                    else:
                        base_act = self.base_policy(z_bp)
                    if base_act.device != z_det.device or base_act.dtype != z_det.dtype:
                        base_act = base_act.to(device=z_det.device, dtype=z_det.dtype)
            return torch.clamp(
                base_act + delta * (self.residual_scale * self.action_scale),
                -self.action_scale,
                self.action_scale,
            )
        return delta * self.action_scale

    def forward(self, latent: Tensor, descriptor: Tensor, state: Tensor | None = None) -> Tensor:
        return self.forward_with_desc_embed(latent, self.desc_embed(descriptor), state=state)


def distill_step(
    actor: LatentActor,
    optimizer: torch.optim.Optimizer,
    latents: Tensor,
    descriptors: Tensor,
    target_actions: Tensor,
    grad_clip: float = 10.0,
    states: Tensor | None = None,
) -> float:
    """Run one behavior-cloning distillation step on detached latents and return scalar MSE loss."""
    optimizer.zero_grad(set_to_none=True)
    pred_actions = (
        actor(latents.detach(), descriptors, state=states)
        if states is not None
        else actor(latents.detach(), descriptors)
    )
    loss = F.mse_loss(pred_actions, target_actions)
    loss.backward()
    trainable = [p for p in actor.parameters() if p.requires_grad]
    nn.utils.clip_grad_norm_(trainable, grad_clip)
    optimizer.step()
    return float(loss.detach().item())


def train_base_bc_policy(
    world_model: ValueEnsemble,
    states: Tensor,
    actions: Tensor,
    *,
    hidden_dim: int = 256,
    action_scale: float = 1.0,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 42,
    sample_weights: Tensor | NDArray[np.floating] | None = None,
    use_raw_state: bool = True,
) -> tuple[BaseBCPolicy, dict[str, list[float]]]:
    """Train a fast offline BC base policy on raw states and/or detached train latents (zero leakage)."""
    if states.ndim != 2 or states.shape[0] < 1 or states.shape[1] != world_model.state_dim:
        raise ValueError(
            f"states must have shape [N, {world_model.state_dim}] with N >= 1; got {tuple(states.shape)}."
        )
    if actions.ndim != 2 or actions.shape[0] != states.shape[0] or actions.shape[1] != world_model.action_dim:
        raise ValueError(
            f"actions must have shape [{states.shape[0]}, {world_model.action_dim}]; got {tuple(actions.shape)}."
        )
    set_seed(seed)
    wm_param = next(world_model.parameters())
    device, dtype = wm_param.device, wm_param.dtype

    w_all: Tensor | None = None
    if sample_weights is not None:
        w_raw = torch.as_tensor(sample_weights, device=device, dtype=dtype).reshape(-1)
        if w_raw.shape[0] != states.shape[0]:
            raise ValueError(
                f"sample_weights must have length {states.shape[0]}; got {w_raw.shape[0]}."
            )
        if not torch.all(torch.isfinite(w_raw)) or torch.any(w_raw < 0.0):
            raise ValueError("sample_weights must be finite and non-negative.")
        w_mean = w_raw.mean()
        if float(w_mean.item()) <= 0.0:
            raise ValueError("sample_weights must have a positive mean.")
        w_all = w_raw / w_mean

    if use_raw_state:
        policy = BaseBCPolicy(
            latent_dim=world_model.config.latent_dim,
            action_dim=world_model.action_dim,
            hidden_dim=hidden_dim,
            action_scale=action_scale,
            state_dim=int(states.shape[-1]),
            obs_mean=world_model.obs_mean,
            obs_std=world_model.obs_std,
        ).to(device=device, dtype=dtype)
    else:
        policy = BaseBCPolicy(
            latent_dim=world_model.config.latent_dim,
            action_dim=world_model.action_dim,
            hidden_dim=hidden_dim,
            action_scale=action_scale,
        ).to(device=device, dtype=dtype)

    s_all = states.to(device=device, dtype=dtype).detach()
    was_training = world_model.training
    world_model.eval()
    with torch.no_grad():
        z_all = world_model.encode(s_all, detach=True)
    world_model.train(was_training)
    a_all = actions.to(device=device, dtype=dtype).detach()

    n_total = z_all.shape[0]
    perm = torch.randperm(n_total, device=device)
    n_val = max(1, round(0.10 * n_total)) if n_total >= 10 else 0
    val_idx = perm[:n_val]
    train_idx = perm[n_val:] if n_val > 0 else perm

    z_train = z_all[train_idx].contiguous()
    a_train = a_all[train_idx].contiguous()
    s_train = s_all[train_idx].contiguous() if use_raw_state else None
    w_train = w_all[train_idx].unsqueeze(-1).contiguous() if w_all is not None else None

    eval_idx = val_idx if n_val > 0 else train_idx
    z_eval = z_all[eval_idx].contiguous()
    a_eval = a_all[eval_idx].contiguous()
    s_eval = s_all[eval_idx].contiguous() if use_raw_state else None

    n_train = z_train.shape[0]
    n_full = n_train // batch_size
    tail_size = n_train % batch_size
    num_batches = n_full + (1 if tail_size > 0 else 0)

    params = list(policy.parameters())
    use_cuda_fused = device.type == "cuda" and dtype == torch.float32
    if use_cuda_fused:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4, fused=True, capturable=True)
    else:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    history: dict[str, list[float]] = {"train_mse": [], "val_mse": []}
    best_val = math.inf
    best_state: dict[str, Tensor] | None = None

    logged_acc = torch.zeros((), device=device, dtype=torch.float64)
    total_acc = torch.zeros((), device=device, dtype=torch.float64) if use_raw_state else logged_acc

    def _bc_step(zb: Tensor, sb: Tensor | None, ab: Tensor, wb: Tensor | None) -> None:
        opt.zero_grad(set_to_none=True)
        if use_raw_state:
            pred_state = policy(zb, state=sb)
            pred_latent = policy(zb, state=None)
            sq_state = (pred_state - ab).pow(2)
            sq_latent = (pred_latent - ab).pow(2)
            if wb is not None:
                loss_state = (wb * sq_state).mean()
                loss_latent = (wb * sq_latent).mean()
            else:
                loss_state = sq_state.mean()
                loss_latent = sq_latent.mean()
            loss = loss_state + loss_latent
            logged = loss_state
        else:
            pred_latent = policy(zb)
            sq_latent = (pred_latent - ab).pow(2)
            loss = (wb * sq_latent).mean() if wb is not None else sq_latent.mean()
            logged = loss
        loss.backward()
        nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        logged_acc.add_(logged.detach().to(torch.float64))
        if use_raw_state:
            total_acc.add_(loss.detach().to(torch.float64))

    use_cuda_graph = use_cuda_fused and epochs > 0 and n_full > 0 and (epochs * n_full) >= 2
    graph_stream: torch.cuda.Stream | None = None
    cuda_graph: torch.cuda.CUDAGraph | None = None
    static_z: Tensor | None = None
    static_a: Tensor | None = None
    static_s: Tensor | None = None
    static_w: Tensor | None = None
    warmup_done = False

    if use_cuda_graph:
        graph_stream = torch.cuda.Stream(device=device)
        static_z = torch.empty((batch_size, z_train.shape[1]), device=device, dtype=dtype)
        static_a = torch.empty((batch_size, a_train.shape[1]), device=device, dtype=dtype)
        static_s = (
            torch.empty((batch_size, s_train.shape[1]), device=device, dtype=dtype)
            if s_train is not None
            else None
        )
        static_w = (
            torch.empty((batch_size, 1), device=device, dtype=dtype)
            if w_train is not None
            else None
        )

    for _ in range(epochs):
        policy.train()
        ep_perm = torch.randperm(n_train, device=device)
        z_ep = z_train[ep_perm]
        a_ep = a_train[ep_perm]
        s_ep = s_train[ep_perm] if s_train is not None else None
        w_ep = w_train[ep_perm] if w_train is not None else None

        logged_acc.zero_()
        if use_raw_state:
            total_acc.zero_()

        if use_cuda_graph:
            assert graph_stream is not None
            assert static_z is not None
            assert static_a is not None
            graph_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(graph_stream):
                for b_idx in range(n_full):
                    start = b_idx * batch_size
                    end = start + batch_size
                    static_z.copy_(z_ep[start:end])
                    static_a.copy_(a_ep[start:end])
                    if static_s is not None and s_ep is not None:
                        static_s.copy_(s_ep[start:end])
                    if static_w is not None and w_ep is not None:
                        static_w.copy_(w_ep[start:end])
                    if not warmup_done:
                        _bc_step(static_z, static_s, static_a, static_w)
                        warmup_done = True
                    elif cuda_graph is None:
                        cuda_graph = torch.cuda.CUDAGraph()
                        with cuda_graph_capture_guard(), torch.cuda.graph(cuda_graph, stream=graph_stream):
                            _bc_step(static_z, static_s, static_a, static_w)
                        cuda_graph.replay()
                    else:
                        cuda_graph.replay()
                if tail_size > 0:
                    tail_start = n_full * batch_size
                    _bc_step(
                        z_ep[tail_start:],
                        None if s_ep is None else s_ep[tail_start:],
                        a_ep[tail_start:],
                        None if w_ep is None else w_ep[tail_start:],
                    )
            torch.cuda.current_stream(device).wait_stream(graph_stream)
        else:
            for start in range(0, n_train, batch_size):
                end = start + batch_size
                _bc_step(
                    z_ep[start:end],
                    None if s_ep is None else s_ep[start:end],
                    a_ep[start:end],
                    None if w_ep is None else w_ep[start:end],
                )

        if use_raw_state:
            logged_sum, total_sum = torch.stack((logged_acc, total_acc)).cpu().tolist()
        else:
            logged_sum = float(logged_acc.item())
            total_sum = logged_sum
        if not (math.isfinite(logged_sum) and math.isfinite(total_sum)):
            raise FloatingPointError("Non-finite loss encountered during BC training.")
        history["train_mse"].append(logged_sum / float(num_batches))

        policy.eval()
        with torch.no_grad():
            eval_pred = policy(z_eval, state=s_eval) if use_raw_state else policy(z_eval)
            val_mse = float(F.mse_loss(eval_pred, a_eval).item())
        history["val_mse"].append(val_mse)
        if val_mse < best_val:
            best_val = val_mse
            if best_state is None:
                best_state = {k: v.detach().clone() for k, v in policy.state_dict().items()}
            else:
                for k, v in policy.state_dict().items():
                    best_state[k].copy_(v.detach())

    if best_state is not None:
        policy.load_state_dict(best_state)
    policy.eval()
    return policy, history


def _precompute_base_actions(
    base_policy: nn.Module,
    z_in: Tensor,
    s_in: Tensor,
    target_device: torch.device,
    target_dtype: torch.dtype,
) -> Tensor:
    """Evaluate a frozen base_policy once across all pool states in bounded chunks."""
    bp_ref = next(base_policy.parameters(), None)
    if bp_ref is None:
        bp_ref = next(base_policy.buffers(), None)
    bp_dev = bp_ref.device if bp_ref is not None else z_in.device
    bp_dt = bp_ref.dtype if bp_ref is not None else z_in.dtype
    use_raw = bool(getattr(base_policy, "uses_raw_state", False))
    n_rows = z_in.shape[0]
    chunk = 65536
    was_training = base_policy.training
    base_policy.eval()
    with torch.no_grad():
        if n_rows <= chunk:
            z_arg = z_in.to(device=bp_dev, dtype=bp_dt) if (bp_dev != z_in.device or bp_dt != z_in.dtype) else z_in
            if use_raw:
                s_arg = s_in.to(device=bp_dev, dtype=bp_dt) if (bp_dev != s_in.device or bp_dt != s_in.dtype) else s_in
                out = base_policy(z_arg, state=s_arg)
            else:
                out = base_policy(z_arg)
            res = out.to(device=target_device, dtype=target_dtype).detach()
        else:
            parts: list[Tensor] = []
            for start in range(0, n_rows, chunk):
                end = start + chunk
                z_c = z_in[start:end]
                z_arg = z_c.to(device=bp_dev, dtype=bp_dt) if (bp_dev != z_c.device or bp_dt != z_c.dtype) else z_c
                if use_raw:
                    s_c = s_in[start:end]
                    s_arg = s_c.to(device=bp_dev, dtype=bp_dt) if (bp_dev != s_c.device or bp_dt != s_c.dtype) else s_c
                    out = base_policy(z_arg, state=s_arg)
                else:
                    out = base_policy(z_arg)
                parts.append(out.to(device=target_device, dtype=target_dtype).detach())
            res = torch.cat(parts, dim=0)
    base_policy.train(was_training)
    return res


def distill_archive(
    actor: LatentActor,
    world_model: ValueEnsemble,
    elite_solutions: NDArray[np.floating] | Tensor,
    elite_descriptors: NDArray[np.floating] | Tensor,
    states: Tensor,
    policy_spec: PolicySpec,
    train_cfg: TrainConfig,
    seed: int = 42,
    base_policy: nn.Module | None = None,
) -> dict[str, list[float]]:
    """Distill archive elites into a single detached-latent System 1 actor."""
    set_seed(seed)
    if policy_spec.latent_dim != actor.latent_dim or policy_spec.action_dim != actor.action_dim:
        raise ValueError(
            f"policy_spec (latent={policy_spec.latent_dim}, action={policy_spec.action_dim}) "
            f"does not match actor (latent={actor.latent_dim}, action={actor.action_dim})."
        )
    if actor.latent_dim != world_model.config.latent_dim or actor.action_dim != world_model.action_dim:
        raise ValueError(
            f"actor (latent={actor.latent_dim}, action={actor.action_dim}) does not match "
            f"world_model (latent={world_model.config.latent_dim}, action={world_model.action_dim})."
        )
    if actor.desc_dim != world_model.desc_dim:
        raise ValueError(f"actor.desc_dim ({actor.desc_dim}) != world_model.desc_dim ({world_model.desc_dim}).")
    if not math.isclose(policy_spec.action_scale, actor.action_scale, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(
            f"policy_spec.action_scale ({policy_spec.action_scale}) != actor.action_scale ({actor.action_scale})."
        )

    actor_param = next(actor.parameters())
    wm_param = next(world_model.parameters())
    device = actor_param.device if actor_param.device.type != "cpu" else wm_param.device
    dtype = actor_param.dtype

    elites_raw = torch.as_tensor(elite_solutions)
    descs_raw = torch.as_tensor(elite_descriptors)
    if elites_raw.ndim != 2 or elites_raw.shape[0] < 1 or elites_raw.shape[1] != policy_spec.param_dim:
        raise ValueError(
            f"elite_solutions must have shape [num_elites>=1, {policy_spec.param_dim}]; "
            f"got {tuple(elites_raw.shape)}."
        )
    if descs_raw.ndim != 2 or descs_raw.shape[0] != elites_raw.shape[0] or descs_raw.shape[1] != actor.desc_dim:
        raise ValueError(
            f"elite_descriptors must have shape [{elites_raw.shape[0]}, {actor.desc_dim}]; "
            f"got {tuple(descs_raw.shape)}."
        )
    if states.ndim != 2 or states.shape[0] < 1 or states.shape[1] != world_model.state_dim:
        raise ValueError(
            f"states must have shape [N>=1, {world_model.state_dim}]; got {tuple(states.shape)}."
        )

    actor.to(device=device)
    if wm_param.device != device:
        world_model.to(device=device)
    wm_param = next(world_model.parameters())
    wm_device, wm_dtype = wm_param.device, wm_param.dtype
    if base_policy is not None:
        base_policy.to(device=device)
        base_policy.eval()

    elites_t = elites_raw.to(device=device, dtype=dtype)
    descs_t = descs_raw.to(device=device, dtype=dtype)

    s_all = states.detach().to(device=device, dtype=dtype)
    was_training = world_model.training
    world_model.eval()
    with torch.no_grad():
        z_all = world_model.encode(
            states.to(device=wm_device, dtype=wm_dtype), detach=True
        ).to(device=device, dtype=dtype)
    world_model.train(was_training)

    n_states = z_all.shape[0]
    perm = torch.randperm(n_states, device=device)

    target_base_all = (
        _precompute_base_actions(base_policy, z_all, s_all, device, dtype)
        if base_policy is not None
        else None
    )
    if actor.base_policy is None:
        actor_base_all = None
    elif actor.base_policy is base_policy:
        actor_base_all = target_base_all
    else:
        actor_base_all = _precompute_base_actions(actor.base_policy, z_all, s_all, device, dtype)

    if n_states >= 10:
        n_val = max(1, round(0.10 * n_states))
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
        val_z = z_all[val_idx].contiguous()
        train_z = z_all[train_idx].contiguous()
        val_target_base = None if target_base_all is None else target_base_all[val_idx].contiguous()
        train_target_base = None if target_base_all is None else target_base_all[train_idx].contiguous()
        val_actor_base = None if actor_base_all is None else actor_base_all[val_idx].contiguous()
        train_actor_base = None if actor_base_all is None else actor_base_all[train_idx].contiguous()
    else:
        val_z = z_all.contiguous()
        train_z = val_z
        val_target_base = None if target_base_all is None else target_base_all.contiguous()
        train_target_base = val_target_base
        val_actor_base = None if actor_base_all is None else actor_base_all.contiguous()
        train_actor_base = val_actor_base

    num_elites = elites_t.shape[0]
    d_z, d_h, d_a = policy_spec.latent_dim, policy_spec.hidden_dim, policy_spec.action_dim
    w1_end = d_z * d_h
    b1_end = w1_end + d_h
    w2_end = b1_end + d_h * d_a
    w1_all = elites_t[:, :w1_end].reshape(num_elites, d_z, d_h).contiguous()
    b1_all = elites_t[:, w1_end:b1_end].unsqueeze(1).contiguous()
    w2_all = elites_t[:, b1_end:w2_end].reshape(num_elites, d_h, d_a).contiguous()
    b2_all = elites_t[:, w2_end:].unsqueeze(1).contiguous()
    res_scale = policy_spec.residual_scale * policy_spec.action_scale

    max_table_bytes = 256 * 1024 * 1024
    chunk_temp_bytes = 128 * 1024 * 1024
    elem_bytes = z_all.element_size()
    n_table_states = train_z.shape[0] + (0 if val_z is train_z else val_z.shape[0])
    use_target_table = (num_elites * n_table_states * d_a * elem_bytes) <= max_table_bytes

    def _build_target_table(z_pool: Tensor, base_pool: Tensor | None) -> Tensor:
        n_pool = z_pool.shape[0]
        table = torch.empty((num_elites, n_pool, d_a), device=device, dtype=dtype)
        per_elite_temp = max(1, n_pool * max(d_h, d_a) * elem_bytes)
        e_chunk = max(1, min(num_elites, chunk_temp_bytes // per_elite_temp))
        with torch.no_grad():
            for e0 in range(0, num_elites, e_chunk):
                e1 = min(num_elites, e0 + e_chunk)
                z_exp = z_pool.unsqueeze(0).expand(e1 - e0, n_pool, d_z)
                hidden = torch.tanh(torch.bmm(z_exp, w1_all[e0:e1]) + b1_all[e0:e1])
                delta = torch.tanh(torch.bmm(hidden, w2_all[e0:e1]) + b2_all[e0:e1])
                if base_pool is not None:
                    table[e0:e1] = torch.clamp(
                        base_pool.unsqueeze(0) + delta * res_scale,
                        -policy_spec.action_scale,
                        policy_spec.action_scale,
                    )
                else:
                    table[e0:e1] = delta * policy_spec.action_scale
        return table

    if use_target_table:
        train_target_table: Tensor | None = _build_target_table(train_z, train_target_base)
        val_target_table: Tensor | None = (
            train_target_table if val_z is train_z else _build_target_table(val_z, val_target_base)
        )
    else:
        train_target_table = None
        val_target_table = None

    def _gather_targets(
        z_pool: Tensor,
        base_pool: Tensor | None,
        table: Tensor | None,
        s_idx: Tensor,
        e_idx: Tensor,
    ) -> tuple[Tensor, Tensor]:
        z_b = z_pool[s_idx]
        if table is not None:
            return z_b, table[e_idx, s_idx]
        with torch.no_grad():
            z_3d = z_b.unsqueeze(1)
            hidden = torch.tanh(torch.bmm(z_3d, w1_all[e_idx]) + b1_all[e_idx])
            delta = torch.tanh(torch.bmm(hidden, w2_all[e_idx]) + b2_all[e_idx]).squeeze(1)
            if base_pool is not None:
                a_target = torch.clamp(
                    base_pool[s_idx] + delta * res_scale,
                    -policy_spec.action_scale,
                    policy_spec.action_scale,
                )
            else:
                a_target = delta * policy_spec.action_scale
        return z_b, a_target

    trainable_params = [p for p in actor.parameters() if p.requires_grad]
    use_cuda_fused = device.type == "cuda" and dtype == torch.float32
    if use_cuda_fused:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=train_cfg.distill_lr,
            weight_decay=train_cfg.weight_decay,
            fused=True,
            capturable=True,
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=train_cfg.distill_lr,
            weight_decay=train_cfg.weight_decay,
        )

    history: dict[str, list[float]] = {"train_mse": [], "val_mse": []}
    best_val = math.inf
    best_state: dict[str, Tensor] | None = None

    n_train = train_z.shape[0]
    n_val = val_z.shape[0]
    batch_size = train_cfg.distill_batch_size
    steps_per_epoch = train_cfg.distill_steps_per_epoch
    val_batches = max(1, train_cfg.val_batches)
    val_bs = min(batch_size, n_val)
    descs_c = descs_t.contiguous()

    train_loss_acc = torch.zeros((), device=device, dtype=torch.float64)
    val_loss_acc = torch.zeros((), device=device, dtype=torch.float64)

    def _distill_train_step(s_idx: Tensor, e_idx: Tensor) -> None:
        optimizer.zero_grad(set_to_none=True)
        z_b, a_b = _gather_targets(train_z, train_target_base, train_target_table, s_idx, e_idx)
        d_b = descs_c[e_idx]
        base_b = None if train_actor_base is None else train_actor_base[s_idx]
        pred_actions = actor.forward_with_desc_embed(z_b, actor.desc_embed(d_b), base_action=base_b)
        loss = F.mse_loss(pred_actions, a_b)
        loss.backward()
        nn.utils.clip_grad_norm_(trainable_params, train_cfg.grad_clip)
        optimizer.step()
        train_loss_acc.add_(loss.detach().to(torch.float64))

    use_cuda_graph = (
        use_cuda_fused
        and train_cfg.distill_epochs > 0
        and steps_per_epoch > 0
        and (train_cfg.distill_epochs * steps_per_epoch) >= 2
    )
    graph_stream: torch.cuda.Stream | None = None
    cuda_graph: torch.cuda.CUDAGraph | None = None
    static_s_idx: Tensor | None = None
    static_e_idx: Tensor | None = None
    warmup_done = False

    if use_cuda_graph:
        graph_stream = torch.cuda.Stream(device=device)
        static_s_idx = torch.empty((batch_size,), device=device, dtype=torch.int64)
        static_e_idx = torch.empty((batch_size,), device=device, dtype=torch.int64)

    for _ in range(train_cfg.distill_epochs):
        actor.train()
        train_loss_acc.zero_()
        if use_cuda_graph:
            assert graph_stream is not None
            assert static_s_idx is not None
            assert static_e_idx is not None
            graph_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(graph_stream):
                for _ in range(steps_per_epoch):
                    torch.randint(0, n_train, (batch_size,), device=device, out=static_s_idx)
                    torch.randint(0, num_elites, (batch_size,), device=device, out=static_e_idx)
                    if not warmup_done:
                        _distill_train_step(static_s_idx, static_e_idx)
                        warmup_done = True
                    elif cuda_graph is None:
                        cuda_graph = torch.cuda.CUDAGraph()
                        with cuda_graph_capture_guard(), torch.cuda.graph(cuda_graph, stream=graph_stream):
                            _distill_train_step(static_s_idx, static_e_idx)
                        cuda_graph.replay()
                    else:
                        cuda_graph.replay()
            torch.cuda.current_stream(device).wait_stream(graph_stream)
        else:
            for _ in range(steps_per_epoch):
                s_idx = torch.randint(0, n_train, (batch_size,), device=device)
                e_idx = torch.randint(0, num_elites, (batch_size,), device=device)
                _distill_train_step(s_idx, e_idx)

        history["train_mse"].append(float(train_loss_acc.item()) / float(steps_per_epoch))

        actor.eval()
        val_loss_acc.zero_()
        with torch.no_grad():
            for _ in range(val_batches):
                s_idx = torch.randint(0, n_val, (val_bs,), device=device)
                e_idx = torch.randint(0, num_elites, (val_bs,), device=device)
                z_v, a_v = _gather_targets(val_z, val_target_base, val_target_table, s_idx, e_idx)
                d_v = descs_c[e_idx]
                base_v = None if val_actor_base is None else val_actor_base[s_idx]
                pred_v = actor.forward_with_desc_embed(z_v, actor.desc_embed(d_v), base_action=base_v)
                val_loss_acc.add_(F.mse_loss(pred_v, a_v).to(torch.float64))
        val_mse = float(val_loss_acc.item()) / float(val_batches)
        history["val_mse"].append(val_mse)
        if math.isfinite(val_mse) and val_mse < best_val:
            best_val = val_mse
            if best_state is None:
                best_state = {k: v.detach().clone() for k, v in actor.state_dict().items()}
            else:
                for k, v in actor.state_dict().items():
                    best_state[k].copy_(v.detach())

    if best_state is not None:
        actor.load_state_dict(best_state)
    actor.eval()
    return history
