"""Offline BC base policy, single descriptor-conditioned latent System 1 actor, and archive distillation."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor

from calibqd.config import TrainConfig
from calibqd.qd import PolicySpec, batched_policy_actions
from calibqd.world_model import ValueEnsemble, _build_mlp, set_seed


class BaseBCPolicy(nn.Module):
    """Offline behavior-cloning base policy pi_BC(a | z) anchoring residual QD skills."""

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        action_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.action_scale = action_scale
        self.net = _build_mlp(latent_dim, hidden_dim, action_dim)

    def forward(self, latent: Tensor) -> Tensor:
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

    def forward(self, latent: Tensor, descriptor: Tensor) -> Tensor:
        # Stop gradients through encoder latents so actor updates never corrupt world-model geometry.
        z_det = latent.detach()
        zc = torch.cat([z_det, self.desc_embed(descriptor)], dim=-1)
        delta = torch.tanh(self.net(zc))
        if self.base_policy is not None:
            with torch.no_grad():
                bp_ref = next(self.base_policy.parameters(), None)
                if bp_ref is None:
                    bp_ref = next(self.base_policy.buffers(), None)
                z_bp = z_det.to(device=bp_ref.device, dtype=bp_ref.dtype) if bp_ref is not None else z_det
                base_act = self.base_policy(z_bp).to(device=z_det.device, dtype=z_det.dtype)
            return torch.clamp(
                base_act + delta * (self.residual_scale * self.action_scale),
                -self.action_scale,
                self.action_scale,
            )
        return delta * self.action_scale


def distill_step(
    actor: LatentActor,
    optimizer: torch.optim.Optimizer,
    latents: Tensor,
    descriptors: Tensor,
    target_actions: Tensor,
    grad_clip: float = 10.0,
) -> float:
    """Run one behavior-cloning distillation step on detached latents and return scalar MSE loss."""
    optimizer.zero_grad(set_to_none=True)
    pred_actions = actor(latents.detach(), descriptors)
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
    hidden_dim: int = 128,
    action_scale: float = 1.0,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[BaseBCPolicy, dict[str, list[float]]]:
    """Train a fast offline BC base policy on detached train latents (zero leakage)."""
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
    policy = BaseBCPolicy(
        latent_dim=world_model.config.latent_dim,
        action_dim=world_model.action_dim,
        hidden_dim=hidden_dim,
        action_scale=action_scale,
    ).to(device=device, dtype=dtype)

    was_training = world_model.training
    world_model.eval()
    with torch.no_grad():
        z_all = world_model.encode(states.to(device=device, dtype=dtype), detach=True)
    world_model.train(was_training)
    a_all = actions.to(device=device, dtype=dtype).detach()

    n_total = z_all.shape[0]
    perm = torch.randperm(n_total, device=device)
    n_val = max(1, round(0.10 * n_total)) if n_total >= 10 else 0
    val_idx = perm[:n_val]
    train_idx = perm[n_val:] if n_val > 0 else perm

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    history: dict[str, list[float]] = {"train_mse": [], "val_mse": []}
    best_val = math.inf
    best_state: dict[str, Tensor] | None = None

    for _ in range(epochs):
        policy.train()
        order = train_idx[torch.randperm(train_idx.shape[0], device=device)]
        losses: list[float] = []
        for start in range(0, order.shape[0], batch_size):
            batch_idx = order[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(policy(z_all[batch_idx]), a_all[batch_idx])
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            opt.step()
            losses.append(float(loss.detach().item()))
        history["train_mse"].append(float(np.mean(losses)))

        policy.eval()
        with torch.no_grad():
            eval_idx = val_idx if n_val > 0 else train_idx
            val_mse = float(F.mse_loss(policy(z_all[eval_idx]), a_all[eval_idx]).item())
        history["val_mse"].append(val_mse)
        if val_mse < best_val:
            best_val = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

    if best_state is not None:
        policy.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in best_state.items()})
    policy.eval()
    return policy, history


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

    was_training = world_model.training
    world_model.eval()
    with torch.no_grad():
        z_all = world_model.encode(
            states.to(device=wm_device, dtype=wm_dtype), detach=True
        ).to(device=device, dtype=dtype)
    world_model.train(was_training)

    n_states = z_all.shape[0]
    perm = torch.randperm(n_states, device=device)
    if n_states >= 10:
        n_val = max(1, round(0.10 * n_states))
        val_z = z_all[perm[:n_val]]
        train_z = z_all[perm[n_val:]]
    else:
        val_z = z_all
        train_z = z_all

    trainable_params = [p for p in actor.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=train_cfg.distill_lr, weight_decay=train_cfg.weight_decay)
    num_elites = elites_t.shape[0]
    history: dict[str, list[float]] = {"train_mse": [], "val_mse": []}
    best_val = math.inf
    best_state: dict[str, Tensor] | None = None

    def _sample_targets(z_pool: Tensor, batch_size: int) -> tuple[Tensor, Tensor, Tensor]:
        s_idx = torch.randint(0, z_pool.shape[0], (batch_size,), device=device)
        e_idx = torch.randint(0, num_elites, (batch_size,), device=device)
        z_batch = z_pool[s_idx]
        p_batch = elites_t[e_idx]
        d_batch = descs_t[e_idx]
        with torch.no_grad():
            a_target = batched_policy_actions(p_batch, z_batch, policy_spec, base_policy=base_policy)
        return z_batch, d_batch, a_target

    for _ in range(train_cfg.distill_epochs):
        actor.train()
        train_losses: list[float] = []
        for _ in range(train_cfg.distill_steps_per_epoch):
            z_b, d_b, a_b = _sample_targets(train_z, train_cfg.distill_batch_size)
            train_losses.append(distill_step(actor, optimizer, z_b, d_b, a_b, grad_clip=train_cfg.grad_clip))
        history["train_mse"].append(float(np.mean(train_losses)))

        actor.eval()
        with torch.no_grad():
            val_losses: list[float] = []
            for _ in range(max(1, train_cfg.val_batches)):
                z_v, d_v, a_v = _sample_targets(val_z, min(train_cfg.distill_batch_size, val_z.shape[0]))
                val_losses.append(float(F.mse_loss(actor(z_v, d_v), a_v).item()))
        val_mse = float(np.mean(val_losses))
        history["val_mse"].append(val_mse)
        if math.isfinite(val_mse) and val_mse < best_val:
            best_val = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}

    if best_state is not None:
        actor.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in best_state.items()})
    actor.eval()
    return history
