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
    cosine_lr: bool = True,
    fit_obs_norm_from_data: bool = True,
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

    if use_raw_state:
        if fit_obs_norm_from_data and s_train is not None and s_train.shape[0] >= 2:
            # Fit raw-state normalizers strictly on the BC training split (zero val/cal/test leakage).
            bc_obs_mean = s_train.mean(dim=0)
            bc_obs_std = torch.clamp(s_train.std(dim=0, unbiased=False), min=1e-3)
        else:
            bc_obs_mean = world_model.obs_mean
            bc_obs_std = world_model.obs_std
        policy = BaseBCPolicy(
            latent_dim=world_model.config.latent_dim,
            action_dim=world_model.action_dim,
            hidden_dim=hidden_dim,
            action_scale=action_scale,
            state_dim=int(states.shape[-1]),
            obs_mean=bc_obs_mean,
            obs_std=bc_obs_std,
        ).to(device=device, dtype=dtype)
    else:
        policy = BaseBCPolicy(
            latent_dim=world_model.config.latent_dim,
            action_dim=world_model.action_dim,
            hidden_dim=hidden_dim,
            action_scale=action_scale,
        ).to(device=device, dtype=dtype)

    eval_idx = val_idx if n_val > 0 else train_idx
    z_eval = z_all[eval_idx].contiguous()
    a_eval = a_all[eval_idx].contiguous()
    s_eval = s_all[eval_idx].contiguous() if use_raw_state else None
    w_eval = w_all[eval_idx].unsqueeze(-1).contiguous() if w_all is not None else None

    n_train = z_train.shape[0]
    n_full = n_train // batch_size
    tail_size = n_train % batch_size
    num_batches = n_full + (1 if tail_size > 0 else 0)

    params = list(policy.parameters())
    use_cuda_fused = device.type == "cuda" and dtype == torch.float32
    lr_tensor: Tensor | None = None
    if use_cuda_fused:
        lr_tensor = torch.tensor(float(lr), device=device, dtype=torch.float32)
        opt = _make_adam_optimizer(
            torch.optim.AdamW, params, lr=lr_tensor, device=device, dtype=dtype, weight_decay=1e-4, capturable=True
        )
    else:
        opt = _make_adam_optimizer(
            torch.optim.AdamW, params, lr=lr, device=device, dtype=dtype, weight_decay=1e-4
        )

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

    for ep_idx in range(epochs):
        if cosine_lr and epochs > 1:
            cos_factor = 0.5 * (1.0 + math.cos(math.pi * float(ep_idx) / float(epochs)))
            cur_lr = float(lr) * (0.05 + 0.95 * cos_factor)
            if lr_tensor is not None:
                lr_tensor.fill_(cur_lr)
            else:
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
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
            eval_sq = (eval_pred - a_eval).pow(2)
            if w_eval is not None:
                val_mse = float(((w_eval * eval_sq).mean() / w_eval.mean().clamp_min(1e-8)).item())
            else:
                val_mse = float(eval_sq.mean().item())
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


def _make_adam_optimizer(
    opt_cls: type[torch.optim.AdamW] | type[torch.optim.Adam],
    params: list[nn.Parameter],
    *,
    lr: float | Tensor,
    device: torch.device,
    dtype: torch.dtype,
    weight_decay: float = 0.0,
    capturable: bool = False,
) -> torch.optim.Optimizer:
    """Create Adam/AdamW with fused kernels on CUDA/CPU float32 and safe non-fused fallback."""
    kwargs: dict[str, Any] = {"lr": lr, "weight_decay": weight_decay}
    if capturable and device.type == "cuda":
        kwargs["capturable"] = True
    if device.type in {"cuda", "cpu"} and dtype == torch.float32:
        try:
            return opt_cls(params, fused=True, **kwargs)
        except (RuntimeError, TypeError, ValueError):
            pass
    return opt_cls(params, **kwargs)


def _prepare_offline_rl_transitions(
    world_model: ValueEnsemble,
    states: Tensor | NDArray[Any],
    actions: Tensor | NDArray[Any],
    rewards: Tensor | NDArray[Any],
    next_states: Tensor | NDArray[Any],
    dones: Tensor | NDArray[Any],
    *,
    hidden_dim: int,
    action_scale: float,
    seed: int,
    check_finite: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, BaseBCPolicy, torch.device, torch.dtype]:
    """Validate offline RL transitions, fit train-only obs normalizers, and initialize BaseBCPolicy."""
    wm_param = next(world_model.parameters())
    device, dtype = wm_param.device, wm_param.dtype
    s_t = torch.as_tensor(states)
    a_t = torch.as_tensor(actions)
    r_t = torch.as_tensor(rewards)
    ns_t = torch.as_tensor(next_states)
    d_t = torch.as_tensor(dones)

    if s_t.ndim != 2 or s_t.shape[0] < 2 or s_t.shape[1] != world_model.state_dim:
        raise ValueError(
            f"states must have shape [N, {world_model.state_dim}] with N >= 2; got {tuple(s_t.shape)}."
        )
    n_total = int(s_t.shape[0])
    if a_t.shape != (n_total, world_model.action_dim) or ns_t.shape != s_t.shape:
        raise ValueError("actions and next_states shapes must align with states.")
    if r_t.reshape(-1).shape[0] != n_total or d_t.reshape(-1).shape[0] != n_total:
        raise ValueError("rewards and dones must match states length.")

    s_all = s_t.detach().to(device=device, dtype=dtype)
    a_all = a_t.detach().to(device=device, dtype=dtype)
    r_all = r_t.detach().to(device=device, dtype=dtype).reshape(-1, 1)
    ns_all = ns_t.detach().to(device=device, dtype=dtype)
    d_raw = d_t.detach().to(device=device, dtype=dtype).reshape(-1, 1)
    if check_finite and not (
        torch.all(torch.isfinite(s_all))
        and torch.all(torch.isfinite(a_all))
        and torch.all(torch.isfinite(r_all))
        and torch.all(torch.isfinite(ns_all))
        and torch.all(torch.isfinite(d_raw))
    ):
        raise ValueError("Offline RL inputs (states, actions, rewards, next_states, dones) must be finite.")
    not_done_all = (1.0 - d_raw).clamp(0.0, 1.0)

    set_seed(seed)

    obs_mean = s_all.mean(dim=0)
    obs_std = torch.clamp(s_all.std(dim=0, unbiased=False), min=1e-3)
    s_norm_all = (s_all - obs_mean) / obs_std
    ns_norm_all = (ns_all - obs_mean) / obs_std

    policy = BaseBCPolicy(
        latent_dim=world_model.config.latent_dim,
        action_dim=world_model.action_dim,
        hidden_dim=hidden_dim,
        action_scale=action_scale,
        state_dim=world_model.state_dim,
        obs_mean=obs_mean,
        obs_std=obs_std,
    ).to(device=device, dtype=dtype)
    if policy.state_net is None:
        raise RuntimeError("BaseBCPolicy failed to initialize raw-state network.")
    return s_all, a_all, r_all, ns_all, not_done_all, s_norm_all, ns_norm_all, policy, device, dtype


def _align_latent_head(
    world_model: ValueEnsemble,
    policy: BaseBCPolicy,
    s_all: Tensor,
    s_norm_all: Tensor,
    *,
    action_scale: float,
    eff_bs: int,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Align BaseBCPolicy's latent fallback head to its trained raw-state actions."""
    if policy.state_net is None:
        raise RuntimeError("BaseBCPolicy raw-state network is required for latent-head alignment.")
    n_total = int(s_all.shape[0])
    was_training = world_model.training
    world_model.eval()
    n_align = min(n_total, 20_000)
    align_idx = torch.randperm(n_total, device=device)[:n_align]
    with torch.no_grad():
        z_align = world_model.encode(s_all[align_idx], detach=True)
        a_target = torch.tanh(policy.state_net(s_norm_all[align_idx])) * action_scale
    world_model.train(was_training)
    lat_opt = _make_adam_optimizer(
        torch.optim.AdamW, list(policy.net.parameters()), lr=1e-3, device=device, dtype=dtype, weight_decay=1e-4
    )
    policy.net.train()
    for _ in range(10):
        perm_a = torch.randperm(n_align, device=device)
        for st_i in range(0, n_align, eff_bs):
            b_idx = perm_a[st_i : st_i + eff_bs]
            lat_opt.zero_grad(set_to_none=True)
            loss_lat = F.mse_loss(torch.tanh(policy.net(z_align[b_idx])) * action_scale, a_target[b_idx])
            loss_lat.backward()
            lat_opt.step()


def train_td3bc_policy(
    world_model: ValueEnsemble,
    states: Tensor,
    actions: Tensor,
    rewards: Tensor,
    next_states: Tensor,
    dones: Tensor,
    *,
    hidden_dim: int = 256,
    action_scale: float = 1.0,
    num_steps: int = 20_000,
    batch_size: int = 512,
    lr: float = 3e-4,
    gamma: float = 0.99,
    tau: float = 0.005,
    policy_noise: float = 0.2,
    noise_clip: float = 0.5,
    policy_freq: int = 2,
    alpha: float = 2.5,
    seed: int = 42,
) -> tuple[BaseBCPolicy, dict[str, list[float]]]:
    """Train a self-contained offline TD3+BC policy (Fujimoto & Gu, 2021) returning BaseBCPolicy.

    All observation normalizers fit strictly on ``states`` (zero validation/calibration/test leakage).
    """
    if num_steps < 1 or batch_size < 1 or policy_freq < 1:
        raise ValueError("num_steps, batch_size, and policy_freq must be >= 1.")
    (
        s_all,
        a_all,
        r_all,
        _ns_all,
        not_done_all,
        s_norm_all,
        ns_norm_all,
        policy,
        device,
        dtype,
    ) = _prepare_offline_rl_transitions(
        world_model,
        states,
        actions,
        rewards,
        next_states,
        dones,
        hidden_dim=hidden_dim,
        action_scale=action_scale,
        seed=seed,
    )
    assert policy.state_net is not None
    n_total = int(s_all.shape[0])
    target_state_net = _build_mlp(world_model.state_dim, hidden_dim, world_model.action_dim).to(
        device=device, dtype=dtype
    )
    target_state_net.load_state_dict(policy.state_net.state_dict())

    q_in_dim = world_model.state_dim + world_model.action_dim
    q1 = _build_mlp(q_in_dim, hidden_dim, 1).to(device=device, dtype=dtype)
    q2 = _build_mlp(q_in_dim, hidden_dim, 1).to(device=device, dtype=dtype)
    q1_targ = _build_mlp(q_in_dim, hidden_dim, 1).to(device=device, dtype=dtype)
    q2_targ = _build_mlp(q_in_dim, hidden_dim, 1).to(device=device, dtype=dtype)
    q1_targ.load_state_dict(q1.state_dict())
    q2_targ.load_state_dict(q2.state_dict())

    critic_params = list(q1.parameters()) + list(q2.parameters())
    actor_params = list(policy.state_net.parameters())
    critic_opt = _make_adam_optimizer(
        torch.optim.AdamW, critic_params, lr=lr, device=device, dtype=dtype, weight_decay=1e-4
    )
    actor_opt = _make_adam_optimizer(
        torch.optim.AdamW, actor_params, lr=lr, device=device, dtype=dtype, weight_decay=1e-4
    )

    eff_bs = min(batch_size, n_total)
    history: dict[str, list[float]] = {"critic_loss": [], "actor_loss": [], "bc_mse": []}
    log_every = max(1, num_steps // 20)
    noise_std = float(policy_noise) * float(action_scale)
    noise_lim = float(noise_clip) * float(action_scale)

    for step in range(1, num_steps + 1):
        idx = torch.randint(0, n_total, (eff_bs,), device=device)
        sb = s_norm_all[idx]
        ab = a_all[idx]
        rb = r_all[idx]
        nsb = ns_norm_all[idx]
        ndb = not_done_all[idx]

        with torch.no_grad():
            noise = (torch.randn_like(ab) * noise_std).clamp(-noise_lim, noise_lim)
            next_a = (torch.tanh(target_state_net(nsb)) * action_scale + noise).clamp(-action_scale, action_scale)
            nsa = torch.cat([nsb, next_a], dim=-1)
            target_q = rb + ndb * gamma * torch.minimum(q1_targ(nsa), q2_targ(nsa))

        sa = torch.cat([sb, ab], dim=-1)
        critic_loss = F.mse_loss(q1(sa), target_q) + F.mse_loss(q2(sa), target_q)
        critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(critic_params, 10.0)
        critic_opt.step()

        actor_loss_val: float | None = None
        bc_mse_val: float | None = None
        if step % policy_freq == 0:
            pi_a = torch.tanh(policy.state_net(sb)) * action_scale
            q_pi = q1(torch.cat([sb, pi_a], dim=-1))
            lmbda = float(alpha) / q_pi.abs().mean().detach().clamp_min(1e-6)
            bc_loss = F.mse_loss(pi_a, ab)
            actor_loss = -lmbda * q_pi.mean() + bc_loss
            actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(actor_params, 10.0)
            actor_opt.step()

            with torch.no_grad():
                for p, tp in zip(q1.parameters(), q1_targ.parameters(), strict=True):
                    tp.data.lerp_(p.data, tau)
                for p, tp in zip(q2.parameters(), q2_targ.parameters(), strict=True):
                    tp.data.lerp_(p.data, tau)
                for p, tp in zip(policy.state_net.parameters(), target_state_net.parameters(), strict=True):
                    tp.data.lerp_(p.data, tau)
            if step % log_every == 0 or step == num_steps:
                actor_loss_val = float(actor_loss.detach().item())
                bc_mse_val = float(bc_loss.detach().item())

        if step % log_every == 0 or step == num_steps:
            c_val = float(critic_loss.detach().item())
            if not math.isfinite(c_val):
                raise FloatingPointError("Non-finite critic loss encountered during TD3+BC training.")
            history["critic_loss"].append(c_val)
            if actor_loss_val is not None:
                history["actor_loss"].append(actor_loss_val)
            if bc_mse_val is not None:
                history["bc_mse"].append(bc_mse_val)

    _align_latent_head(
        world_model,
        policy,
        s_all,
        s_norm_all,
        action_scale=action_scale,
        eff_bs=eff_bs,
        device=device,
        dtype=dtype,
    )
    policy.eval()
    return policy, history


def _build_relu_mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, out_dim),
    )


def train_iql_policy(
    world_model: ValueEnsemble,
    states: Tensor | NDArray[Any],
    actions: Tensor | NDArray[Any],
    rewards: Tensor | NDArray[Any],
    next_states: Tensor | NDArray[Any],
    dones: Tensor | NDArray[Any],
    *,
    hidden_dim: int = 256,
    action_scale: float = 1.0,
    num_steps: int = 40_000,
    batch_size: int = 256,
    lr: float = 3e-4,
    actor_lr: float = 5e-4,
    gamma: float = 0.99,
    tau: float = 0.005,
    expectile: float = 0.7,
    actor_mode: str = "ddpg_bc",
    q_alpha: float = 0.5,
    beta: float = 3.0,
    max_weight: float = 100.0,
    warmup_vq_steps: int | None = None,
    reward_scale: float | None = None,
    policy_freq: int = 1,
    second_pool_start: int | None = None,
    first_pool_ratio: float | None = None,
    seed: int = 42,
) -> tuple[BaseBCPolicy, dict[str, list[float]]]:
    """Train offline Implicit Q-Learning (Kostrikov et al., 2022) returning BaseBCPolicy.

    Fits an expectile state-value critic V(s) and twin Q-critics with constant critic LR and
    cosine actor LR, then extracts the actor via BC-regularized target-Q maximization
    (``actor_mode='ddpg_bc'``) or advantage-weighted regression (``actor_mode='awr'``).
    All normalizers fit strictly on training transitions (zero validation/calibration/test leakage).
    """
    if num_steps < 1 or batch_size < 1:
        raise ValueError("num_steps and batch_size must be >= 1.")
    if not (0.0 < expectile < 1.0):
        raise ValueError(f"expectile must be in (0, 1); got {expectile}.")
    if actor_mode not in {"ddpg_bc", "awr"}:
        raise ValueError(f"actor_mode must be 'ddpg_bc' or 'awr'; got {actor_mode!r}.")
    if q_alpha < 0.0 or not math.isfinite(q_alpha):
        raise ValueError(f"q_alpha must be finite and >= 0; got {q_alpha}.")
    if beta <= 0.0 or max_weight < 1.0:
        raise ValueError(f"Require beta > 0 and max_weight >= 1; got beta={beta}, max_weight={max_weight}.")
    if not (0.0 < tau <= 1.0) or not (0.0 <= gamma < 1.0):
        raise ValueError(f"Require tau in (0, 1] and gamma in [0, 1); got tau={tau}, gamma={gamma}.")
    if reward_scale is not None and (not math.isfinite(reward_scale) or reward_scale <= 0.0):
        raise ValueError(f"reward_scale must be finite and > 0; got {reward_scale}.")
    if policy_freq < 1:
        raise ValueError(f"policy_freq must be >= 1; got {policy_freq}.")

    (
        s_all,
        a_all,
        r_all,
        _ns_all,
        not_done_all,
        s_norm_all,
        ns_norm_all,
        policy,
        device,
        dtype,
    ) = _prepare_offline_rl_transitions(
        world_model,
        states,
        actions,
        rewards,
        next_states,
        dones,
        hidden_dim=hidden_dim,
        action_scale=action_scale,
        seed=seed,
        check_finite=True,
    )
    assert policy.state_net is not None
    n_total = int(s_all.shape[0])
    sa_all = torch.cat([s_norm_all, a_all], dim=-1)

    # Scale rewards strictly on train statistics without mean-shifting so terminal done=1 targets stay exact.
    if reward_scale is not None:
        r_scale = float(reward_scale)
    else:
        r_std = float(r_all.std(unbiased=False).item())
        r_abs = float(r_all.abs().mean().item())
        r_scale = max(r_std, r_abs, 1e-3)
    r_scaled_all = r_all / r_scale

    q_in_dim = world_model.state_dim + world_model.action_dim
    v_net = _build_relu_mlp(world_model.state_dim, hidden_dim, 1).to(device=device, dtype=dtype)
    q1 = _build_relu_mlp(q_in_dim, hidden_dim, 1).to(device=device, dtype=dtype)
    q2 = _build_relu_mlp(q_in_dim, hidden_dim, 1).to(device=device, dtype=dtype)
    q1_targ = _build_relu_mlp(q_in_dim, hidden_dim, 1).to(device=device, dtype=dtype)
    q2_targ = _build_relu_mlp(q_in_dim, hidden_dim, 1).to(device=device, dtype=dtype)
    q1_targ.load_state_dict(q1.state_dict())
    q2_targ.load_state_dict(q2.state_dict())
    for p_t in list(q1_targ.parameters()) + list(q2_targ.parameters()):
        p_t.requires_grad_(False)

    v_params = list(v_net.parameters())
    q_src_params = list(q1.parameters()) + list(q2.parameters())
    q_targ_params = list(q1_targ.parameters()) + list(q2_targ.parameters())
    vq_params = v_params + q_src_params
    actor_params = list(policy.state_net.parameters())

    use_cuda_graph = device.type == "cuda" and dtype == torch.float32 and num_steps >= 2
    act_lr_t = torch.tensor(float(actor_lr), device=device, dtype=torch.float32) if use_cuda_graph else None
    q_w_buf = torch.tensor(0.0, device=device, dtype=dtype)
    warm_vq = min(5_000, max(1, num_steps // 4)) if warmup_vq_steps is None else max(0, int(warmup_vq_steps))
    if warm_vq == 0:
        q_w_buf.fill_(float(q_alpha))

    opt_vq = _make_adam_optimizer(
        torch.optim.Adam, vq_params, lr=lr, device=device, dtype=dtype, capturable=use_cuda_graph
    )
    opt_act = _make_adam_optimizer(
        torch.optim.Adam,
        actor_params,
        lr=act_lr_t if act_lr_t is not None else actor_lr,
        device=device,
        dtype=dtype,
        capturable=use_cuda_graph,
    )

    eff_bs = min(batch_size, n_total)
    use_mixed_pool = (
        second_pool_start is not None
        and first_pool_ratio is not None
        and 0 < int(second_pool_start) < n_total
        and 0.0 < float(first_pool_ratio) < 1.0
        and eff_bs >= 2
    )
    pool_split = int(second_pool_start) if use_mixed_pool and second_pool_start is not None else 0
    n_pool_first = (
        max(1, min(eff_bs - 1, round(eff_bs * float(first_pool_ratio))))
        if use_mixed_pool and first_pool_ratio is not None
        else eff_bs
    )
    history: dict[str, list[float]] = {"v_loss": [], "q_loss": [], "actor_loss": []}
    log_every = max(1, num_steps // 20)
    lr_update_every = max(1, min(500, num_steps // 20))
    zero_loss = torch.zeros((), device=device, dtype=dtype)

    def _vq_step(
        sb: Tensor, rb: Tensor, nsb: Tensor, ndb: Tensor, sa: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        with torch.no_grad():
            q_t = torch.minimum(q1_targ(sa), q2_targ(sa))
            target_q = rb + ndb * gamma * v_net(nsb)

        v_pred = v_net(sb)
        diff = q_t - v_pred
        v_weight = torch.where(diff > 0.0, expectile, 1.0 - expectile)
        v_loss = (v_weight * diff.pow(2)).mean()
        q_loss = F.mse_loss(q1(sa), target_q) + F.mse_loss(q2(sa), target_q)

        opt_vq.zero_grad(set_to_none=True)
        (v_loss + q_loss).backward()
        nn.utils.clip_grad_norm_(vq_params, 10.0)
        opt_vq.step()

        with torch.no_grad():
            torch._foreach_lerp_(q_targ_params, q_src_params, tau)
        return v_loss.detach(), q_loss.detach(), q_t, v_pred.detach()

    def _actor_step(
        sb: Tensor, ab: Tensor, q_t: Tensor, v_pred_det: Tensor, *, use_q_term: bool = True
    ) -> Tensor:
        assert policy.state_net is not None
        pi_a = torch.tanh(policy.state_net(sb)) * action_scale
        if actor_mode == "ddpg_bc":
            if use_q_term:
                sa_pi = torch.cat([sb, pi_a], dim=-1)
                q_pi = torch.minimum(q1_targ(sa_pi), q2_targ(sa_pi))
                lmbda = q_w_buf / q_pi.abs().mean().detach().clamp_min(1e-3)
                actor_loss = -lmbda * q_pi.mean() + F.mse_loss(pi_a, ab)
            else:
                actor_loss = F.mse_loss(pi_a, ab)
        else:
            with torch.no_grad():
                adv = q_t - v_pred_det
                weights = torch.exp((beta * adv).clamp(max=20.0)).clamp(max=max_weight)
            actor_loss = (weights * (pi_a - ab).pow(2).mean(dim=-1, keepdim=True)).mean()

        opt_act.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(actor_params, 10.0)
        opt_act.step()
        return actor_loss.detach()

    def _record_losses(vl_t: Tensor, ql_t: Tensor, al_t: Tensor) -> None:
        v_val = float(vl_t.item())
        q_val = float(ql_t.item())
        a_val = float(al_t.item())
        if not (math.isfinite(v_val) and math.isfinite(q_val) and math.isfinite(a_val)):
            raise FloatingPointError("Non-finite loss encountered during IQL training.")
        history["v_loss"].append(v_val)
        history["q_loss"].append(q_val)
        history["actor_loss"].append(a_val)

    if use_cuda_graph:
        if act_lr_t is None:
            raise RuntimeError("CUDA graph actor LR tensor was not initialized.")
        idx_buf = torch.empty((eff_bs,), device=device, dtype=torch.long)
        v_out = torch.empty((), device=device, dtype=dtype)
        q_out = torch.empty((), device=device, dtype=dtype)
        a_out = torch.empty((), device=device, dtype=dtype)
        graph_stream = torch.cuda.Stream(device=device)
        vq_graph: torch.cuda.CUDAGraph | None = None
        vq_warmed = False
        cuda_graph: torch.cuda.CUDAGraph | None = None
        full_warmed = False

        def _vq_graph_body() -> None:
            vl, ql, _qt, _vp = _vq_step(
                s_norm_all.index_select(0, idx_buf),
                r_scaled_all.index_select(0, idx_buf),
                ns_norm_all.index_select(0, idx_buf),
                not_done_all.index_select(0, idx_buf),
                sa_all.index_select(0, idx_buf),
            )
            v_out.copy_(vl)
            q_out.copy_(ql)
            a_out.zero_()

        def _full_graph_body() -> None:
            sb = s_norm_all.index_select(0, idx_buf)
            ab = a_all.index_select(0, idx_buf)
            vl, ql, qt, vp = _vq_step(
                sb,
                r_scaled_all.index_select(0, idx_buf),
                ns_norm_all.index_select(0, idx_buf),
                not_done_all.index_select(0, idx_buf),
                sa_all.index_select(0, idx_buf),
            )
            al = _actor_step(sb, ab, qt, vp)
            v_out.copy_(vl)
            q_out.copy_(ql)
            a_out.copy_(al)

        graph_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(graph_stream):
            for step in range(1, num_steps + 1):
                if step == warm_vq:
                    q_w_buf.fill_(float(q_alpha))
                if step % lr_update_every == 0:
                    cos_f = 0.5 * (1.0 + math.cos(math.pi * float(step) / float(num_steps)))
                    act_lr_t.fill_(float(actor_lr) * max(0.05, cos_f))
                if use_mixed_pool:
                    idx_buf[:n_pool_first].random_(0, pool_split)
                    idx_buf[n_pool_first:].random_(pool_split, n_total)
                else:
                    idx_buf.random_(0, n_total)
                update_actor = ((actor_mode == "ddpg_bc") or (step >= warm_vq)) and (step % policy_freq == 0)
                if not update_actor:
                    if not vq_warmed:
                        _vq_graph_body()
                        vq_warmed = True
                    elif vq_graph is None:
                        vq_graph = torch.cuda.CUDAGraph()
                        with cuda_graph_capture_guard(), torch.cuda.graph(vq_graph, stream=graph_stream):
                            _vq_graph_body()
                        vq_graph.replay()
                    else:
                        vq_graph.replay()
                else:
                    if not full_warmed:
                        _full_graph_body()
                        full_warmed = True
                    elif cuda_graph is None:
                        cuda_graph = torch.cuda.CUDAGraph()
                        with cuda_graph_capture_guard(), torch.cuda.graph(cuda_graph, stream=graph_stream):
                            _full_graph_body()
                        cuda_graph.replay()
                    else:
                        cuda_graph.replay()

                if step % log_every == 0 or step == num_steps:
                    _record_losses(v_out, q_out, a_out)
        torch.cuda.current_stream(device).wait_stream(graph_stream)
    else:
        idx_buf_cpu = torch.empty((eff_bs,), device=device, dtype=torch.long)
        last_al = zero_loss
        for step in range(1, num_steps + 1):
            if step == warm_vq:
                q_w_buf.fill_(float(q_alpha))
            if step % lr_update_every == 0:
                cos_f = 0.5 * (1.0 + math.cos(math.pi * float(step) / float(num_steps)))
                cur_alr = float(actor_lr) * max(0.05, cos_f)
                for pg in opt_act.param_groups:
                    pg["lr"] = cur_alr
            if use_mixed_pool:
                idx_buf_cpu[:n_pool_first].random_(0, pool_split)
                idx_buf_cpu[n_pool_first:].random_(pool_split, n_total)
            else:
                idx_buf_cpu.random_(0, n_total)
            sb = s_norm_all.index_select(0, idx_buf_cpu)
            vl, ql, qt, vp = _vq_step(
                sb,
                r_scaled_all.index_select(0, idx_buf_cpu),
                ns_norm_all.index_select(0, idx_buf_cpu),
                not_done_all.index_select(0, idx_buf_cpu),
                sa_all.index_select(0, idx_buf_cpu),
            )
            if (actor_mode == "ddpg_bc" or step >= warm_vq) and (step % policy_freq == 0):
                use_q = (step >= warm_vq) and (q_alpha > 0.0)
                last_al = _actor_step(sb, a_all.index_select(0, idx_buf_cpu), qt, vp, use_q_term=use_q)
            if step % log_every == 0 or step == num_steps:
                _record_losses(vl, ql, last_al)

    _align_latent_head(
        world_model,
        policy,
        s_all,
        s_norm_all,
        action_scale=action_scale,
        eff_bs=eff_bs,
        device=device,
        dtype=dtype,
    )
    policy.eval()
    return policy, history


class BehaviorConditionedPolicy(nn.Module):
    """Offline behavior-conditioned policy pi_RvS(a | s, d_target) (anti-QD baseline)."""

    def __init__(
        self,
        state_dim: int,
        desc_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        action_scale: float = 1.0,
        *,
        obs_mean: Tensor | None = None,
        obs_std: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.desc_dim = int(desc_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_scale = float(action_scale)
        mean_t = (
            torch.zeros(self.state_dim, dtype=torch.float32)
            if obs_mean is None
            else obs_mean.detach().to(dtype=torch.float32).reshape(self.state_dim).clone()
        )
        std_t = (
            torch.ones(self.state_dim, dtype=torch.float32)
            if obs_std is None
            else torch.clamp(obs_std.detach().to(dtype=torch.float32).reshape(self.state_dim), min=1e-6).clone()
        )
        self.register_buffer("obs_mean", mean_t)
        self.register_buffer("obs_std", std_t)
        self.net = _build_relu_mlp(self.state_dim + self.desc_dim, self.hidden_dim, self.action_dim)

    def forward(self, state: Tensor, target_desc: Tensor) -> Tensor:
        obs_mean = self.obs_mean
        obs_std = self.obs_std
        assert isinstance(obs_mean, Tensor)
        assert isinstance(obs_std, Tensor)
        s = state.detach().to(device=obs_mean.device, dtype=obs_mean.dtype)
        d = target_desc.detach().to(device=obs_mean.device, dtype=obs_mean.dtype)
        s_norm = (s - obs_mean) / obs_std
        return torch.tanh(self.net(torch.cat([s_norm, d], dim=-1))) * self.action_scale


def train_rvs_policy(
    world_model: ValueEnsemble,
    states: Tensor | NDArray[Any],
    actions: Tensor | NDArray[Any],
    rewards: Tensor | NDArray[Any],
    next_states: Tensor | NDArray[Any],
    dones: Tensor | NDArray[Any],
    descriptors: Tensor | NDArray[Any],
    *,
    hidden_dim: int = 256,
    action_scale: float = 1.0,
    num_steps: int = 25_000,
    batch_size: int = 256,
    lr: float = 3e-4,
    gamma: float = 0.99,
    tau: float = 0.005,
    expectile: float = 0.7,
    beta: float = 3.0,
    max_weight: float = 100.0,
    seed: int = 42,
) -> tuple[BehaviorConditionedPolicy, dict[str, list[float]]]:
    """Train offline Behavior-Conditioned IQL (RvS) actor with IQL advantage weights."""
    if num_steps < 1 or batch_size < 1:
        raise ValueError("num_steps and batch_size must be >= 1.")
    (
        s_all,
        a_all,
        r_all,
        _ns_all,
        not_done_all,
        s_norm_all,
        ns_norm_all,
        base_stub,
        device,
        dtype,
    ) = _prepare_offline_rl_transitions(
        world_model,
        states,
        actions,
        rewards,
        next_states,
        dones,
        hidden_dim=hidden_dim,
        action_scale=action_scale,
        seed=seed,
        check_finite=True,
    )
    n_total = int(s_all.shape[0])
    d_all = torch.as_tensor(descriptors, device=device, dtype=dtype)
    if d_all.ndim != 2 or d_all.shape != (n_total, world_model.desc_dim) or not torch.all(torch.isfinite(d_all)):
        raise ValueError(f"descriptors must be finite [{n_total}, {world_model.desc_dim}]; got {tuple(d_all.shape)}.")

    r_std = float(r_all.std(unbiased=False).item())
    r_abs = float(r_all.abs().mean().item())
    r_scaled = r_all / max(r_std, r_abs, 1e-3)

    sa_all = torch.cat([s_norm_all, a_all], dim=-1)
    q_in = world_model.state_dim + world_model.action_dim
    v_net = _build_relu_mlp(world_model.state_dim, hidden_dim, 1).to(device=device, dtype=dtype)
    q1 = _build_relu_mlp(q_in, hidden_dim, 1).to(device=device, dtype=dtype)
    q2 = _build_relu_mlp(q_in, hidden_dim, 1).to(device=device, dtype=dtype)
    q1_t = _build_relu_mlp(q_in, hidden_dim, 1).to(device=device, dtype=dtype)
    q2_t = _build_relu_mlp(q_in, hidden_dim, 1).to(device=device, dtype=dtype)
    q1_t.load_state_dict(q1.state_dict())
    q2_t.load_state_dict(q2.state_dict())
    for p_t in list(q1_t.parameters()) + list(q2_t.parameters()):
        p_t.requires_grad_(False)

    obs_mean = base_stub.obs_mean
    obs_std = base_stub.obs_std
    assert isinstance(obs_mean, Tensor)
    assert isinstance(obs_std, Tensor)
    policy = BehaviorConditionedPolicy(
        state_dim=world_model.state_dim,
        desc_dim=world_model.desc_dim,
        action_dim=world_model.action_dim,
        hidden_dim=hidden_dim,
        action_scale=action_scale,
        obs_mean=obs_mean,
        obs_std=obs_std,
    ).to(device=device, dtype=dtype)

    vq_params = list(v_net.parameters()) + list(q1.parameters()) + list(q2.parameters())
    q_src_params = list(q1.parameters()) + list(q2.parameters())
    q_targ_params = list(q1_t.parameters()) + list(q2_t.parameters())
    opt_vq = _make_adam_optimizer(torch.optim.Adam, vq_params, lr=lr, device=device, dtype=dtype)
    opt_act = _make_adam_optimizer(torch.optim.Adam, list(policy.net.parameters()), lr=max(lr, 1e-3), device=device, dtype=dtype)

    eff_bs = min(batch_size, n_total)
    vq_steps = max(1, num_steps // 3)
    log_every = max(1, num_steps // 20)
    history: dict[str, list[float]] = {"v_loss": [], "actor_loss": []}

    for step in range(1, num_steps + 1):
        idx = torch.randint(0, n_total, (eff_bs,), device=device)
        sb = s_norm_all[idx]
        ab = a_all[idx]
        db = d_all[idx]
        with torch.no_grad():
            q_val = torch.minimum(q1_t(sa_all[idx]), q2_t(sa_all[idx]))
            target_q = r_scaled[idx] + not_done_all[idx] * gamma * v_net(ns_norm_all[idx])
        v_pred = v_net(sb)
        diff = q_val - v_pred
        v_w = torch.where(diff > 0.0, expectile, 1.0 - expectile)
        v_loss = (v_w * diff.pow(2)).mean()
        q_loss = F.mse_loss(q1(sa_all[idx]), target_q) + F.mse_loss(q2(sa_all[idx]), target_q)
        opt_vq.zero_grad(set_to_none=True)
        (v_loss + q_loss).backward()
        nn.utils.clip_grad_norm_(vq_params, 10.0)
        opt_vq.step()
        with torch.no_grad():
            torch._foreach_lerp_(q_targ_params, q_src_params, tau)

        a_loss_val = 0.0
        if step >= vq_steps:
            with torch.no_grad():
                adv = q_val - v_pred.detach()
                adv_centered = adv - adv.mean()
                awr_w = torch.exp((beta * adv_centered).clamp(min=-20.0, max=20.0)).clamp(max=max_weight)
                awr_w = awr_w / awr_w.mean().clamp_min(1e-6)
            pi_a = torch.tanh(policy.net(torch.cat([sb, db], dim=-1))) * action_scale
            act_loss = (awr_w * (pi_a - ab).pow(2).mean(dim=-1, keepdim=True)).mean()
            opt_act.zero_grad(set_to_none=True)
            act_loss.backward()
            nn.utils.clip_grad_norm_(policy.net.parameters(), 10.0)
            opt_act.step()
            a_loss_val = float(act_loss.detach().item())
        if step % log_every == 0 or step == num_steps:
            history["v_loss"].append(float(v_loss.detach().item()))
            history["actor_loss"].append(a_loss_val)

    policy.eval()
    return policy, history


def train_mobile_mopo_policy(
    world_model: ValueEnsemble,
    states: Tensor | NDArray[Any],
    actions: Tensor | NDArray[Any],
    rewards: Tensor | NDArray[Any],
    next_states: Tensor | NDArray[Any],
    dones: Tensor | NDArray[Any],
    *,
    base_policy: BaseBCPolicy | None = None,
    hidden_dim: int = 256,
    action_scale: float = 1.0,
    num_steps: int = 30_000,
    batch_size: int = 256,
    rollout_horizon: int = 5,
    num_rollout_starts: int = 4096,
    rollout_noise_std: float = 0.15,
    penalty_coef: float = 1.0,
    real_ratio: float = 0.5,
    gamma: float = 0.99,
    seed: int = 42,
) -> tuple[BaseBCPolicy, dict[str, list[float]]]:
    """Train offline uncertainty-penalized MBRL (MOPO/MOBILE-style) on the shared ValueEnsemble."""
    if rollout_horizon < 1 or num_rollout_starts < 1:
        raise ValueError("rollout_horizon and num_rollout_starts must be >= 1.")
    if not (0.0 < real_ratio <= 1.0):
        raise ValueError(f"real_ratio must lie in (0, 1]; got {real_ratio}.")

    wm_param = next(world_model.parameters())
    device, dtype = wm_param.device, wm_param.dtype
    s_np = np.asarray(states, dtype=np.float32)
    a_np = np.asarray(actions, dtype=np.float32)
    r_np = np.asarray(rewards, dtype=np.float32).reshape(-1)
    ns_np = np.asarray(next_states, dtype=np.float32)
    d_np = np.asarray(dones, dtype=np.bool_).reshape(-1)
    n_real = int(s_np.shape[0])
    if n_real < 2:
        raise ValueError("Need at least 2 real transitions for MOBILE/MOPO training.")

    set_seed(seed)
    rng = np.random.default_rng(seed)
    r_min, r_max = float(np.min(r_np)), float(np.max(r_np))

    # Generate chunked h-step uncertainty-penalized imagined transitions strictly offline (0 env steps).
    anchor = world_model.state_delta_anchor
    second_pool_start: int | None = None
    first_pool_ratio: float | None = None
    if anchor is not None and real_ratio < 1.0:
        was_wm_train = world_model.training
        world_model.eval()
        try:
            with torch.no_grad():
                n_starts = min(num_rollout_starts, n_real)
                start_idx = rng.choice(n_real, size=n_starts, replace=False)
                k = world_model.config.ensemble_size
                obs_std = anchor.obs_std.to(device=device, dtype=dtype)
                spread_w = anchor.spread_weights.to(device=device, dtype=dtype)
                bp_dev = next(base_policy.parameters()).device if base_policy is not None else None
                chunk_size = 1024
                syn_s_chunks: list[NDArray[np.float32]] = []
                syn_a_chunks: list[NDArray[np.float32]] = []
                syn_r_chunks: list[NDArray[np.float32]] = []
                syn_ns_chunks: list[NDArray[np.float32]] = []
                for c_lo in range(0, n_starts, chunk_size):
                    c_idx = start_idx[c_lo : c_lo + chunk_size]
                    cur_s = torch.as_tensor(s_np[c_idx], device=device, dtype=dtype)
                    c_n = int(cur_s.shape[0])
                    for _ in range(rollout_horizon):
                        z_cur = world_model.encode(cur_s, detach=True)
                        if base_policy is not None and bp_dev is not None:
                            a_base = base_policy(
                                z_cur.to(bp_dev),
                                state=cur_s.to(bp_dev) if base_policy.uses_raw_state else None,
                            ).to(device=device, dtype=dtype)
                        else:
                            a_base = torch.zeros((c_n, world_model.action_dim), device=device, dtype=dtype)
                        a_step = torch.clamp(
                            a_base + torch.randn_like(a_base) * float(rollout_noise_std * action_scale),
                            -action_scale,
                            action_scale,
                        )
                        s_k = cur_s.unsqueeze(0).expand(k, -1, -1)
                        a_k = a_step.unsqueeze(0).expand(k, -1, -1)
                        deltas_k = anchor.predict_deltas_per_head(s_k, a_k)
                        ns_k = s_k + deltas_k
                        ns_mean = ns_k.mean(dim=0)
                        u_dyn = ((ns_k / obs_std).std(dim=0, unbiased=False) * spread_w).sum(dim=-1)
                        z_k = z_cur.unsqueeze(0).expand(k, -1, -1)
                        r_k = world_model.predict_rewards_k(z_k, a_k)
                        r_pen = (r_k.mean(dim=0) - float(penalty_coef) * (u_dyn + r_k.std(dim=0, unbiased=False))).clamp(
                            min=r_min - abs(r_max - r_min), max=r_max
                        )
                        syn_s_chunks.append(cur_s.cpu().numpy().astype(np.float32))
                        syn_a_chunks.append(a_step.cpu().numpy().astype(np.float32))
                        syn_r_chunks.append(r_pen.cpu().numpy().astype(np.float32))
                        syn_ns_chunks.append(ns_mean.cpu().numpy().astype(np.float32))
                        cur_s = ns_mean
                s_syn = np.concatenate(syn_s_chunks, axis=0)
                a_syn = np.concatenate(syn_a_chunks, axis=0)
                r_syn = np.concatenate(syn_r_chunks, axis=0)
                ns_syn = np.concatenate(syn_ns_chunks, axis=0)
                d_syn = np.zeros(s_syn.shape[0], dtype=np.bool_)
        finally:
            world_model.train(was_wm_train)

        # Keep all real and imagined transitions without duplication and sample exact real_ratio per minibatch.
        s_mix = np.concatenate([s_np, s_syn], axis=0)
        a_mix = np.concatenate([a_np, a_syn], axis=0)
        r_mix = np.concatenate([r_np, r_syn], axis=0)
        ns_mix = np.concatenate([ns_np, ns_syn], axis=0)
        d_mix = np.concatenate([d_np, d_syn], axis=0)
        if s_syn.shape[0] > 0:
            second_pool_start = n_real
            first_pool_ratio = float(real_ratio)
    else:
        s_mix, a_mix, r_mix, ns_mix, d_mix = s_np, a_np, r_np, ns_np, d_np

    return train_iql_policy(
        world_model,
        s_mix,
        a_mix,
        r_mix,
        ns_mix,
        d_mix,
        hidden_dim=hidden_dim,
        action_scale=action_scale,
        num_steps=num_steps,
        batch_size=batch_size,
        gamma=gamma,
        second_pool_start=second_pool_start,
        first_pool_ratio=first_pool_ratio,
        seed=seed,
    )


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
    optimizer = _make_adam_optimizer(
        torch.optim.AdamW,
        trainable_params,
        lr=train_cfg.distill_lr,
        device=device,
        dtype=dtype,
        weight_decay=train_cfg.weight_decay,
        capturable=use_cuda_fused,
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
