"""Hindsight-conditioned value-predictive world model and detached state-delta ensemble."""

from __future__ import annotations

import gc
import math
import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from calibqd.config import TrainConfig, WorldModelConfig


def set_seed(seed: int) -> None:
    """Pin Python, NumPy, and PyTorch RNG states for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def cuda_graph_capture_guard() -> Iterator[None]:
    """Collect garbage and pause cyclic GC so CUDAGraph.__del__ never fires during capture."""
    gc.collect()
    was_enabled = gc.isenabled()
    if was_enabled:
        gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve 'auto' to CUDA when available, and fail fast if CUDA is requested without a GPU."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device '{device}' but torch.cuda.is_available() is False.")
    return resolved


def _build_mlp(in_dim: int, hidden_dim: int, out_dim: int, num_hidden: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur_dim = in_dim
    for _ in range(num_hidden):
        layers.extend([nn.Linear(cur_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()])
        cur_dim = hidden_dim
    layers.append(nn.Linear(cur_dim, out_dim))
    return nn.Sequential(*layers)


@dataclass(frozen=True)
class RolloutStats:
    head_returns: Tensor      # [K, B]
    mean_return: Tensor       # [B]
    value_spread: Tensor      # [B]
    final_latents: Tensor     # [K, B, D_z]
    state_delta_spread: Tensor | None = None  # [B]


class EnsembleLinear(nn.Module):
    """Batched K-member linear layer mapping [K, ..., in_dim] -> [K, ..., out_dim]."""

    def __init__(self, ensemble_size: int, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.ensemble_size = ensemble_size
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_dim, out_dim))
        self.bias = nn.Parameter(torch.empty(ensemble_size, out_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_dim)
        for idx in range(self.ensemble_size):
            nn.init.kaiming_uniform_(self.weight[idx].T, a=math.sqrt(5))
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 3:
            return torch.bmm(x, self.weight) + self.bias.unsqueeze(1)
        leading = x.shape[1:-1]
        flat = x.reshape(self.ensemble_size, -1, self.in_dim)
        out = torch.bmm(flat, self.weight) + self.bias.unsqueeze(1)
        return out.reshape(self.ensemble_size, *leading, self.out_dim)


class EnsembleLayerNorm(nn.Module):
    """Per-head LayerNorm over the last feature dimension of [K, ..., D]."""

    def __init__(self, ensemble_size: int, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(ensemble_size, dim))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, dim))

    def forward(self, x: Tensor) -> Tensor:
        normed = F.layer_norm(x, (self.dim,), eps=self.eps)
        if x.ndim == 3:
            return normed * self.weight.unsqueeze(1) + self.bias.unsqueeze(1)
        shape = (x.shape[0],) + (1,) * (x.ndim - 2) + (self.dim,)
        return normed * self.weight.view(shape) + self.bias.view(shape)


class EnsembleMLP(nn.Module):
    """Vectorized K-member MLP executing all heads in one batched GPU kernel."""

    def __init__(
        self,
        ensemble_size: int,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_hidden: int = 2,
    ) -> None:
        super().__init__()
        self.ensemble_size = ensemble_size
        self.linears = nn.ModuleList()
        self.norms = nn.ModuleList()
        cur_dim = in_dim
        for _ in range(num_hidden):
            self.linears.append(EnsembleLinear(ensemble_size, cur_dim, hidden_dim))
            self.norms.append(EnsembleLayerNorm(ensemble_size, hidden_dim))
            cur_dim = hidden_dim
        self.out_layer = EnsembleLinear(ensemble_size, cur_dim, out_dim)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 3:
            h = x
            for lin, norm in zip(self.linears, self.norms, strict=True):
                h = F.silu(norm(lin(h)))
            return self.out_layer(h)
        leading = x.shape[1:-1]
        h = x.reshape(self.ensemble_size, -1, x.shape[-1])
        for lin, norm in zip(self.linears, self.norms, strict=True):
            h = F.silu(norm(lin(h)))
        return self.out_layer(h).reshape(self.ensemble_size, *leading, self.out_layer.out_dim)

    def forward_shared(self, x: Tensor) -> Tensor:
        """Broadcast a shared tensor [..., in_dim] across K heads -> [K, ..., out_dim]."""
        return self.forward(x.unsqueeze(0).expand(self.ensemble_size, *x.shape))


class StateDeltaEnsemble(nn.Module):
    """Detached epistemic K-member state-delta ensemble."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int,
        ensemble_size: int,
    ) -> None:
        super().__init__()
        if state_dim < 1 or action_dim < 1 or hidden_dim < 1 or ensemble_size < 2:
            raise ValueError("state_dim, action_dim, hidden_dim must be >= 1 and ensemble_size >= 2.")
        self.state_dim = state_dim
        self.ensemble_size = ensemble_size
        self.heads = EnsembleMLP(ensemble_size, state_dim + action_dim, hidden_dim, state_dim)
        self.register_buffer("obs_mean", torch.zeros(state_dim))
        self.register_buffer("obs_std", torch.ones(state_dim))
        self.register_buffer("delta_std", torch.ones(state_dim))
        self.register_buffer("spread_weights", torch.full((state_dim,), 1.0 / float(state_dim)))

    def set_normalizers(self, obs_mean: Tensor, obs_std: Tensor, delta_std: Tensor) -> None:
        self.obs_mean.copy_(obs_mean.to(device=self.obs_mean.device, dtype=self.obs_mean.dtype))
        self.obs_std.copy_(torch.clamp(obs_std.to(device=self.obs_std.device, dtype=self.obs_std.dtype), min=1e-3))
        self.delta_std.copy_(
            torch.clamp(delta_std.to(device=self.delta_std.device, dtype=self.delta_std.dtype), min=1e-3)
        )

    def set_spread_weights(self, weights: Tensor) -> None:
        w = weights.detach().to(device=self.spread_weights.device, dtype=self.spread_weights.dtype).reshape(-1)
        if w.shape[0] != self.state_dim:
            raise ValueError(f"spread_weights length {w.shape[0]} != state_dim={self.state_dim}.")
        if not bool(torch.all(torch.isfinite(w)).item()) or bool(torch.any(w < 0.0).item()):
            raise ValueError("spread_weights must be finite and non-negative.")
        w_sum = float(w.sum().item())
        if w_sum <= 0.0:
            raise ValueError("spread_weights must have a positive sum.")
        self.spread_weights.copy_(w / w_sum)

    def _norm_state(self, state: Tensor) -> Tensor:
        return (state - self.obs_mean) / self.obs_std

    def predict_deltas_per_head(self, states_k: Tensor, actions_k: Tensor) -> Tensor:
        """Predict deltas when each ensemble head carries its own trajectory [K, ..., D]."""
        inputs = torch.cat([self._norm_state(states_k), actions_k], dim=-1)
        return self.heads(inputs) * self.delta_std

    def predict_mean_delta(self, state: Tensor, action: Tensor) -> Tensor:
        """Predict ensemble-mean delta across K heads (bit-exact with predict_stats(...)[0])."""
        inputs = torch.cat([self._norm_state(state), action], dim=-1)
        mean_norm = self.heads.forward_shared(inputs)
        return (mean_norm * self.delta_std).mean(dim=0)

    def predict_stats(self, state: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        inputs = torch.cat([self._norm_state(state), action], dim=-1)
        mean_norm = self.heads.forward_shared(inputs)
        mean_delta = (mean_norm * self.delta_std).mean(dim=0)
        # Pure epistemic disagreement in dimensionless delta_std units ([C57] RWM-U style).
        spread = (mean_norm.std(dim=0, unbiased=False) * self.spread_weights).sum(dim=-1)
        return mean_delta, spread

    def compute_loss(self, state: Tensor, action: Tensor, next_state: Tensor) -> Tensor:
        target_norm = (next_state - state) / self.delta_std
        inputs = torch.cat([self._norm_state(state), action], dim=-1)
        mean_norm = self.heads.forward_shared(inputs)
        return ((mean_norm - target_norm.unsqueeze(0)) ** 2).mean()


class ValueEnsemble(nn.Module):
    """Decoder-free value-predictive world-model ensemble conditioned on behavior descriptor c."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        desc_dim: int,
        aux_dim: int = 2,
        config: WorldModelConfig | None = None,
    ) -> None:
        super().__init__()
        if state_dim < 1 or action_dim < 1 or desc_dim < 1 or aux_dim < 1:
            raise ValueError("state_dim, action_dim, desc_dim, and aux_dim must all be >= 1.")
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.desc_dim = desc_dim
        self.aux_dim = aux_dim
        self.config = config or WorldModelConfig()

        d_z = self.config.latent_dim
        h = self.config.hidden_dim
        k = self.config.ensemble_size

        self.encoder = _build_mlp(state_dim, h, d_z)
        self.dynamics_heads = EnsembleMLP(k, d_z + action_dim, h, d_z)
        self.reward_heads = EnsembleMLP(k, d_z + action_dim, h, 1)
        self.value_heads = EnsembleMLP(k, d_z + desc_dim, h, 1)
        self.aux_heads = EnsembleMLP(k, d_z, h, aux_dim)
        self.state_delta_anchor = (
            StateDeltaEnsemble(
                state_dim,
                action_dim,
                hidden_dim=min(h, 128),
                ensemble_size=k,
            )
            if self.config.use_state_delta_anchor
            else None
        )

        # Train-only normalization buffers (identity by default; saved automatically in checkpoints).
        self.register_buffer("obs_mean", torch.zeros(state_dim))
        self.register_buffer("obs_std", torch.ones(state_dim))
        self.register_buffer("return_mean", torch.zeros(()))
        self.register_buffer("return_std", torch.ones(()))
        self.register_buffer("reward_mean", torch.zeros(()))
        self.register_buffer("reward_std", torch.ones(()))
        self.register_buffer("aux_mean", torch.zeros(aux_dim))
        self.register_buffer("aux_std", torch.ones(aux_dim))
        self._graph_version: int = 0
        self._value_spread_mode: str = "horizon_matched"
        self._discount_cache: dict[tuple[int, float, torch.device, torch.dtype], Tensor] = {}

    @property
    def value_spread_mode(self) -> str:
        return self._value_spread_mode

    @value_spread_mode.setter
    def value_spread_mode(self, mode: str) -> None:
        if mode not in {"horizon_matched", "latent", "state_anchored"}:
            raise ValueError(
                "value_spread_mode must be 'horizon_matched', 'latent', or 'state_anchored'; "
                f"got {mode!r}."
            )
        if mode != self._value_spread_mode:
            self._value_spread_mode = mode
            self._graph_version += 1

    def use_state_anchored_value_spread(self, horizon: int) -> bool:
        """Return True when value_spread should be computed along state-delta rollouts."""
        if self.state_delta_anchor is None:
            return False
        if self._value_spread_mode == "horizon_matched":
            return horizon <= self.config.online_window
        return self._value_spread_mode == "state_anchored"

    def train(self, mode: bool = True) -> ValueEnsemble:
        if mode or self.training:
            self._graph_version += 1
        return super().train(mode)

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        sd = state_dict
        if (
            self.state_delta_anchor is not None
            and "state_delta_anchor.spread_weights" not in state_dict
        ):
            # Backward-compatible load of checkpoints saved before spread_weights existed.
            sd = dict(state_dict)
            sd["state_delta_anchor.spread_weights"] = torch.full(
                (self.state_dim,),
                1.0 / float(self.state_dim),
                dtype=self.state_delta_anchor.spread_weights.dtype,
            )
        result = super().load_state_dict(sd, strict=strict, assign=assign)
        self._graph_version += 1
        return result

    def _get_discounts(
        self,
        horizon: int,
        discount: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        key = (int(horizon), float(discount), device, dtype)
        cached = self._discount_cache.get(key)
        if cached is None:
            cached = torch.pow(
                torch.full((horizon,), float(discount), device=device, dtype=dtype),
                torch.arange(horizon, device=device, dtype=dtype),
            )
            self._discount_cache[key] = cached
        return cached

    def set_normalizers(
        self,
        *,
        obs_mean: Tensor,
        obs_std: Tensor,
        return_mean: float,
        return_std: float,
        reward_mean: float,
        reward_std: float,
        aux_mean: Tensor,
        aux_std: Tensor,
        delta_std: Tensor | None = None,
    ) -> None:
        """Set train-split normalization statistics so ValueEnsemble trains at O(1) variance."""
        dev, dt = self.obs_mean.device, self.obs_mean.dtype
        om = obs_mean.to(device=dev, dtype=dt)
        os_ = torch.clamp(obs_std.to(device=dev, dtype=dt), min=1e-3)
        self.obs_mean.copy_(om)
        self.obs_std.copy_(os_)
        self.return_mean.fill_(float(return_mean))
        self.return_std.fill_(max(float(return_std), 1e-3))
        self.reward_mean.fill_(float(reward_mean))
        self.reward_std.fill_(max(float(reward_std), 1e-3))
        self.aux_mean.copy_(aux_mean.to(device=dev, dtype=dt))
        self.aux_std.copy_(torch.clamp(aux_std.to(device=dev, dtype=dt), min=1e-3))
        if self.state_delta_anchor is not None:
            ds = os_ if delta_std is None else delta_std.to(device=dev, dtype=dt)
            self.state_delta_anchor.set_normalizers(om, os_, ds)
        self._graph_version += 1

    def fit_normalizers(self, train_episodes: Sequence[Any]) -> None:
        """Fit observation, delta, reward, return, and aux normalizers strictly on train_episodes."""
        if not train_episodes:
            raise ValueError("train_episodes must be non-empty.")
        first = train_episodes[0]
        state_dim = int(first.states.shape[1])
        aux_dim = int(first.aux_targets.shape[1])

        count = 0
        s_sum = np.zeros(state_dim, dtype=np.float64)
        d_sum = np.zeros(state_dim, dtype=np.float64)
        a_sum = np.zeros(aux_dim, dtype=np.float64)
        r_sum = 0.0
        g_sum = 0.0
        for ep in train_episodes:
            s_ep = np.asarray(ep.states, dtype=np.float64)
            ns_ep = np.asarray(ep.next_states, dtype=np.float64)
            r_ep = np.asarray(ep.rewards, dtype=np.float64)
            g_ep = np.asarray(ep.mc_returns, dtype=np.float64)
            aux_ep = np.asarray(ep.aux_targets, dtype=np.float64)
            count += int(s_ep.shape[0])
            s_sum += s_ep.sum(axis=0)
            d_sum += (ns_ep - s_ep).sum(axis=0)
            a_sum += aux_ep.sum(axis=0)
            r_sum += float(r_ep.sum())
            g_sum += float(g_ep.sum())

        inv_n = 1.0 / float(count)
        s_mean = s_sum * inv_n
        d_mean = d_sum * inv_n
        a_mean = a_sum * inv_n
        r_mean = r_sum * inv_n
        g_mean = g_sum * inv_n

        s_sq = np.zeros(state_dim, dtype=np.float64)
        d_sq = np.zeros(state_dim, dtype=np.float64)
        a_sq = np.zeros(aux_dim, dtype=np.float64)
        r_sq = 0.0
        g_sq = 0.0
        for ep in train_episodes:
            s_ep = np.asarray(ep.states, dtype=np.float64)
            ns_ep = np.asarray(ep.next_states, dtype=np.float64)
            r_ep = np.asarray(ep.rewards, dtype=np.float64)
            g_ep = np.asarray(ep.mc_returns, dtype=np.float64)
            aux_ep = np.asarray(ep.aux_targets, dtype=np.float64)
            s_diff = s_ep - s_mean
            d_diff = (ns_ep - s_ep) - d_mean
            a_diff = aux_ep - a_mean
            s_sq += np.einsum("ij,ij->j", s_diff, s_diff)
            d_sq += np.einsum("ij,ij->j", d_diff, d_diff)
            a_sq += np.einsum("ij,ij->j", a_diff, a_diff)
            r_diff = r_ep - r_mean
            g_diff = g_ep - g_mean
            r_sq += float(np.dot(r_diff, r_diff))
            g_sq += float(np.dot(g_diff, g_diff))

        self.set_normalizers(
            obs_mean=torch.as_tensor(s_mean.astype(np.float32), dtype=torch.float32),
            obs_std=torch.as_tensor(np.sqrt(s_sq * inv_n).astype(np.float32), dtype=torch.float32),
            return_mean=float(g_mean),
            return_std=float(math.sqrt(g_sq * inv_n)),
            reward_mean=float(r_mean),
            reward_std=float(math.sqrt(r_sq * inv_n)),
            aux_mean=torch.as_tensor(a_mean.astype(np.float32), dtype=torch.float32),
            aux_std=torch.as_tensor(np.sqrt(a_sq * inv_n).astype(np.float32), dtype=torch.float32),
            delta_std=torch.as_tensor(np.sqrt(d_sq * inv_n).astype(np.float32), dtype=torch.float32),
        )

    def encode(self, state: Tensor, detach: bool = False) -> Tensor:
        """Encode state into shared latent representation [..., D_z]."""
        if detach:
            with torch.no_grad():
                return self.encoder((state.detach() - self.obs_mean) / self.obs_std)
        return self.encoder((state - self.obs_mean) / self.obs_std)

    def encode_k(self, state: Tensor, detach: bool = False) -> Tensor:
        """Broadcast shared latent encoding across K ensemble heads [K, ..., D_z]."""
        z = self.encode(state, detach=detach)
        return z.unsqueeze(0).expand(self.config.ensemble_size, *z.shape)

    def step_canonical_latent(self, latent: Tensor, action: Tensor) -> Tensor:
        """Advance shared latent one step using the K-head ensemble mean transition."""
        za = torch.cat([latent, action], dim=-1)
        return latent + self.dynamics_heads.forward_shared(za).mean(dim=0)

    def predict_rewards_k(self, latents_k: Tensor, actions_k: Tensor) -> Tensor:
        """Predict unscaled K-head rewards [K, ...] from per-head latents/actions."""
        return self.reward_heads(torch.cat([latents_k, actions_k], dim=-1)).squeeze(-1) * self.reward_std + self.reward_mean

    def predict_values_k(self, latents_k: Tensor, descriptors_k: Tensor) -> Tensor:
        """Predict unscaled K-head values [K, ...] from per-head latents/descriptors."""
        raw = self.value_heads(torch.cat([latents_k, descriptors_k], dim=-1)).squeeze(-1)
        return raw * self.return_std + self.return_mean

    def mean_value(self, state: Tensor, descriptor: Tensor) -> Tensor:
        desc_k = descriptor.unsqueeze(0).expand(self.config.ensemble_size, *descriptor.shape)
        return self.predict_values_k(self.encode_k(state), desc_k).mean(dim=0)

    def rollout_return_stats(
        self,
        state: Tensor,
        actions: Tensor,
        descriptor: Tensor,
        gamma: float | None = None,
    ) -> RolloutStats:
        """Roll out K independent latent heads over action sequence [B, L, A] in physical return units."""
        if actions.ndim != 3 or actions.shape[1] < 1:
            raise ValueError(f"actions must have shape [B, L, A] with L >= 1; got {tuple(actions.shape)}")
        discount = self.config.gamma if gamma is None else gamma
        _, horizon, _ = actions.shape
        k = self.config.ensemble_size

        z_cur = self.encode_k(state)
        z_steps: list[Tensor] = [z_cur]
        for step in range(horizon):
            act_k = actions[:, step, :].unsqueeze(0).expand(k, -1, -1)
            z_cur = z_cur + self.dynamics_heads(torch.cat([z_cur, act_k], dim=-1))
            z_steps.append(z_cur)

        z_prev = torch.stack(z_steps[:-1], dim=2)
        act_all = actions.unsqueeze(0).expand(k, -1, -1, -1)
        rewards_all = self.predict_rewards_k(z_prev, act_all)

        discounts = self._get_discounts(horizon, float(discount), state.device, state.dtype)
        returns = torch.sum(rewards_all * discounts.view(1, 1, horizon), dim=2)

        final_latents = z_steps[-1]
        desc_k = descriptor.unsqueeze(0).expand(k, -1, -1)
        v_end = self.predict_values_k(final_latents, desc_k)
        returns = returns + (float(discount) ** horizon) * v_end

        if self.state_delta_anchor is not None:
            if self.use_state_anchored_value_spread(horizon):
                # Short-horizon state-anchored value spread tracks local dynamics errors cleanly
                # without long-horizon open-loop state-space compounding.
                dyn_spread, value_spread = self._rollout_state_delta_and_value_spread(
                    state, actions, descriptor, discount
                )
            else:
                dyn_spread = self._rollout_state_delta_spread(state, actions)
                value_spread = returns.std(dim=0, unbiased=False)
        else:
            dyn_spread = None
            value_spread = returns.std(dim=0, unbiased=False)
        return RolloutStats(
            head_returns=returns,
            mean_return=returns.mean(dim=0),
            value_spread=value_spread,
            final_latents=final_latents,
            state_delta_spread=dyn_spread,
        )

    def _rollout_state_delta_and_value_spread(
        self,
        state: Tensor,
        actions: Tensor,
        descriptor: Tensor,
        discount: float,
    ) -> tuple[Tensor, Tensor]:
        assert self.state_delta_anchor is not None
        k = self.config.ensemble_size
        cur_k = state.detach().unsqueeze(0).expand(k, -1, -1)
        obs_std = self.state_delta_anchor.obs_std
        spread_w = self.state_delta_anchor.spread_weights
        ret_k = torch.zeros((k, state.shape[0]), device=state.device, dtype=state.dtype)
        spreads: list[Tensor] = []
        factor = 1.0
        for step in range(actions.shape[1]):
            z_k = self.encode(cur_k, detach=True)
            act_k = actions[:, step, :].detach().unsqueeze(0).expand(k, -1, -1)
            ret_k = ret_k + factor * self.predict_rewards_k(z_k, act_k)
            cur_k = cur_k + self.state_delta_anchor.predict_deltas_per_head(cur_k, act_k)
            # Multi-step compounding trajectory divergence across K independent state rollouts ([C57]).
            spreads.append(((cur_k / obs_std).std(dim=0, unbiased=False) * spread_w).sum(dim=-1))
            factor *= float(discount)
        z_end = self.encode(cur_k, detach=True)
        desc_k = descriptor.unsqueeze(0).expand(k, -1, -1)
        ret_k = ret_k + factor * self.predict_values_k(z_end, desc_k)
        return torch.stack(spreads, dim=0).mean(dim=0), ret_k.std(dim=0, unbiased=False)

    def _rollout_state_delta_spread(self, state: Tensor, actions: Tensor) -> Tensor | None:
        if self.state_delta_anchor is None:
            return None
        k = self.config.ensemble_size
        cur_k = state.detach().unsqueeze(0).expand(k, -1, -1)
        obs_std = self.state_delta_anchor.obs_std
        spread_w = self.state_delta_anchor.spread_weights
        spreads: list[Tensor] = []
        for step in range(actions.shape[1]):
            act_k = actions[:, step, :].detach().unsqueeze(0).expand(k, -1, -1)
            cur_k = cur_k + self.state_delta_anchor.predict_deltas_per_head(cur_k, act_k)
            # Multi-step compounding trajectory divergence across K independent state rollouts ([C57]).
            spreads.append(((cur_k / obs_std).std(dim=0, unbiased=False) * spread_w).sum(dim=-1))
        return torch.stack(spreads, dim=0).mean(dim=0)

    def compute_loss(
        self,
        states: Tensor,
        actions: Tensor,
        rewards: Tensor,
        mc_returns: Tensor,
        aux_targets: Tensor,
        descriptors: Tensor,
        mc_returns_start: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute normalized horizon-averaged L_WM across K heads plus detached state-delta loss."""
        if (
            actions.ndim != 3
            or actions.shape[0] < 1
            or actions.shape[1] < 1
            or actions.shape[2] != self.action_dim
        ):
            raise ValueError(
                f"actions must have shape [B, H, {self.action_dim}] with B >= 1, H >= 1; "
                f"got {tuple(actions.shape)}"
            )
        batch_size, horizon, _ = actions.shape
        if states.ndim != 3 or states.shape != (batch_size, horizon + 1, self.state_dim):
            raise ValueError(
                f"states must have shape [{batch_size}, {horizon + 1}, {self.state_dim}]; "
                f"got {tuple(states.shape)}"
            )
        if rewards.ndim != 2 or rewards.shape != (batch_size, horizon):
            raise ValueError(
                f"rewards must have shape [{batch_size}, {horizon}]; got {tuple(rewards.shape)}"
            )
        if mc_returns.ndim != 2 or mc_returns.shape != (batch_size, horizon):
            raise ValueError(
                f"mc_returns must have shape [{batch_size}, {horizon}]; got {tuple(mc_returns.shape)}"
            )
        if aux_targets.ndim != 3 or aux_targets.shape != (batch_size, horizon, self.aux_dim):
            raise ValueError(
                f"aux_targets must have shape [{batch_size}, {horizon}, {self.aux_dim}]; "
                f"got {tuple(aux_targets.shape)}"
            )
        if descriptors.ndim != 2 or descriptors.shape != (batch_size, self.desc_dim):
            raise ValueError(
                f"descriptors must have shape [{batch_size}, {self.desc_dim}]; "
                f"got {tuple(descriptors.shape)}"
            )
        k = self.config.ensemble_size
        discount = self.config.gamma

        if mc_returns_start is not None and (
            mc_returns_start.ndim != 1 or mc_returns_start.shape[0] != batch_size
        ):
            raise ValueError(
                f"mc_returns_start must have shape [{batch_size}]; "
                f"got {tuple(mc_returns_start.shape)}"
            )

        z_cur = self.encode_k(states[:, 0, :])
        target_latents = self.encode_k(states[:, 1:, :].reshape(-1, self.state_dim), detach=True)
        target_latents = target_latents.view(k, batch_size, horizon, self.config.latent_dim)

        z_steps: list[Tensor] = [z_cur]
        for step in range(horizon):
            act_k = actions[:, step, :].unsqueeze(0).expand(k, -1, -1)
            z_cur = z_cur + self.dynamics_heads(torch.cat([z_cur, act_k], dim=-1))
            z_steps.append(z_cur)

        z_all = torch.stack(z_steps, dim=2)
        z_prev = z_all[:, :, :-1, :]
        z_next = z_all[:, :, 1:, :]

        act_all = actions.unsqueeze(0).expand(k, -1, -1, -1)
        rew_pred_norm = self.reward_heads(torch.cat([z_prev, act_all], dim=-1)).squeeze(-1)
        desc_all = descriptors.unsqueeze(0).unsqueeze(2).expand(k, -1, horizon + 1, -1)
        val_pred_norm = self.value_heads(torch.cat([z_all, desc_all], dim=-1)).squeeze(-1)
        aux_pred_norm = self.aux_heads(z_next)

        rew_target_norm = (rewards - self.reward_mean) / self.reward_std
        mc_target_norm = (mc_returns - self.return_mean) / self.return_std
        aux_target_norm = (aux_targets - self.aux_mean) / self.aux_std

        weights = self._get_discounts(horizon, float(discount), states.device, states.dtype).view(1, 1, horizon)

        rew_loss = (((rew_pred_norm - rew_target_norm.unsqueeze(0)) ** 2) * weights).mean()
        val_next_loss = (((val_pred_norm[:, :, 1:] - mc_target_norm.unsqueeze(0)) ** 2) * weights).mean()
        aux_loss = (torch.mean((aux_pred_norm - aux_target_norm.unsqueeze(0)) ** 2, dim=-1) * weights).mean()
        cons_loss = (torch.mean((z_next - target_latents) ** 2, dim=-1) * weights).mean()

        if mc_returns_start is not None:
            mc0_norm = (mc_returns_start - self.return_mean) / self.return_std
            v0_loss = ((val_pred_norm[:, :, 0] - mc0_norm.unsqueeze(0)) ** 2).mean()
            val_loss = (v0_loss + val_next_loss * float(horizon)) / float(horizon + 1)
        else:
            val_loss = val_next_loss

        wm_total = (
            val_loss
            + rew_loss
            + self.config.aux_loss_weight * aux_loss
            + self.config.consistency_loss_weight * cons_loss
        )

        out = {
            "wm_total": wm_total,
            "value_loss": val_loss,
            "reward_loss": rew_loss,
            "aux_loss": aux_loss,
            "consistency_loss": cons_loss,
        }
        if self.state_delta_anchor is not None:
            flat_s = states[:, :-1, :].reshape(-1, self.state_dim).detach()
            flat_a = actions.reshape(-1, self.action_dim).detach()
            flat_ns = states[:, 1:, :].reshape(-1, self.state_dim).detach()
            out["state_delta_loss"] = self.state_delta_anchor.compute_loss(flat_s, flat_a, flat_ns)
        return out


def _loss_from_batch(
    world_model: ValueEnsemble,
    batch: dict[str, Tensor],
    device: torch.device,
) -> dict[str, Tensor]:
    mc_start = batch.get("mc_returns_start")
    return world_model.compute_loss(
        states=batch["states"].to(device=device),
        actions=batch["actions"].to(device=device),
        rewards=batch["rewards"].to(device=device),
        mc_returns=batch["mc_returns"].to(device=device),
        aux_targets=batch["aux_targets"].to(device=device),
        descriptors=batch["descriptors"].to(device=device),
        mc_returns_start=None if mc_start is None else mc_start.to(device=device),
    )


def _snapshot_state_dict(module: nn.Module) -> dict[str, Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _snapshot_state_dict_device(module: nn.Module) -> dict[str, Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _align_batch_to_device(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    aligned: dict[str, Tensor] = {
        "states": batch["states"].to(device=device),
        "actions": batch["actions"].to(device=device),
        "rewards": batch["rewards"].to(device=device),
        "mc_returns": batch["mc_returns"].to(device=device),
        "aux_targets": batch["aux_targets"].to(device=device),
        "descriptors": batch["descriptors"].to(device=device),
    }
    mc_start = batch.get("mc_returns_start")
    if mc_start is not None:
        aligned["mc_returns_start"] = mc_start.to(device=device)
    return aligned


def _batch_shape_signature(aligned: Mapping[str, Tensor]) -> tuple[tuple[str, tuple[int, ...], torch.dtype], ...]:
    return tuple((k, tuple(v.shape), v.dtype) for k, v in sorted(aligned.items()))


def train_world_model(
    world_model: ValueEnsemble,
    sample_train_batch: Callable[[int], dict[str, Tensor]],
    sample_val_batch: Callable[[int], dict[str, Tensor]],
    train_cfg: TrainConfig,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, list[float]]:
    """Train ValueEnsemble and its detached StateDeltaEnsemble with strictly separate optimizers."""
    set_seed(seed)
    target_device = resolve_device(train_cfg.device) if device is None else torch.device(device)
    world_model.to(target_device)

    wm_modules: dict[str, nn.Module] = {
        "encoder": world_model.encoder,
        "dynamics_heads": world_model.dynamics_heads,
        "reward_heads": world_model.reward_heads,
        "value_heads": world_model.value_heads,
        "aux_heads": world_model.aux_heads,
    }
    wm_params = [p for mod in wm_modules.values() for p in mod.parameters() if p.requires_grad]
    use_cuda = target_device.type == "cuda"
    wm_opt = torch.optim.AdamW(
        wm_params,
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
        fused=use_cuda,
        capturable=use_cuda,
    )

    anchor = world_model.state_delta_anchor
    anchor_params = [p for p in anchor.parameters() if p.requires_grad] if anchor is not None else []
    anchor_opt = (
        torch.optim.AdamW(
            anchor_params,
            lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay,
            fused=use_cuda,
            capturable=use_cuda,
        )
        if anchor is not None
        else None
    )

    loss_keys = ["wm_total", "value_loss", "reward_loss", "aux_loss", "consistency_loss"]
    if anchor is not None:
        loss_keys.append("state_delta_loss")
    wm_idx = loss_keys.index("wm_total")
    delta_idx = loss_keys.index("state_delta_loss") if anchor is not None else -1
    history: dict[str, list[float]] = {
        f"{split}_{key}": [] for split in ("train", "val") for key in loss_keys
    }

    best_wm_val = math.inf
    best_wm_states: dict[str, dict[str, Tensor]] | None = None
    best_anchor_val = math.inf
    best_anchor_state: dict[str, Tensor] | None = None
    epochs_without_improve = 0

    train_acc = [torch.zeros((), device=target_device, dtype=torch.float32) for _ in loss_keys]
    val_acc = [torch.zeros((), device=target_device, dtype=torch.float32) for _ in loss_keys]

    def _run_step(aligned: dict[str, Tensor]) -> None:
        losses = _loss_from_batch(world_model, aligned, target_device)
        wm_opt.zero_grad(set_to_none=True)
        losses["wm_total"].backward()
        nn.utils.clip_grad_norm_(wm_params, train_cfg.grad_clip)
        wm_opt.step()

        if anchor_opt is not None and "state_delta_loss" in losses:
            anchor_opt.zero_grad(set_to_none=True)
            losses["state_delta_loss"].backward()
            nn.utils.clip_grad_norm_(anchor_params, train_cfg.grad_clip)
            anchor_opt.step()

        for idx, key in enumerate(loss_keys):
            train_acc[idx].add_(losses[key].detach())

    use_graph = use_cuda and (train_cfg.epochs * train_cfg.steps_per_epoch > 1)
    cap_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=target_device) if use_graph else None
    train_graph: torch.cuda.CUDAGraph | None = None
    static_batch: dict[str, Tensor] | None = None
    graph_sig: tuple[tuple[str, tuple[int, ...], torch.dtype], ...] | None = None

    use_val_graph = use_cuda and (train_cfg.epochs * train_cfg.val_batches > 1)
    val_graph: torch.cuda.CUDAGraph | None = None
    val_static_batch: dict[str, Tensor] | None = None
    val_graph_sig: tuple[tuple[str, tuple[int, ...], torch.dtype], ...] | None = None

    def _run_val_step(aligned: dict[str, Tensor]) -> None:
        losses = _loss_from_batch(world_model, aligned, target_device)
        for idx, key in enumerate(loss_keys):
            val_acc[idx].add_(losses[key].detach())

    for _ in range(train_cfg.epochs):
        world_model.train()
        for acc_t in train_acc:
            acc_t.zero_()

        for _ in range(train_cfg.steps_per_epoch):
            aligned = _align_batch_to_device(sample_train_batch(train_cfg.batch_size), target_device)
            if use_graph and cap_stream is not None:
                sig = _batch_shape_signature(aligned)
                if train_graph is None:
                    # Step 0 runs eagerly on cap_stream to warm up caches, AdamW states, and AccumulateGrad stream binding.
                    static_batch = {k: v.clone() for k, v in aligned.items()}
                    graph_sig = sig
                    cap_stream.wait_stream(torch.cuda.current_stream(target_device))
                    with torch.cuda.stream(cap_stream):
                        _run_step(static_batch)
                    torch.cuda.current_stream(target_device).wait_stream(cap_stream)

                    # Capture subsequent steps on the same side stream for zero stream-mismatch overhead.
                    train_graph = torch.cuda.CUDAGraph()
                    with cuda_graph_capture_guard(), torch.cuda.graph(train_graph, stream=cap_stream):
                        _run_step(static_batch)
                elif sig == graph_sig and static_batch is not None:
                    for key, val in aligned.items():
                        static_batch[key].copy_(val)
                    train_graph.replay()
                else:
                    # Variable-shape fallback executes on cap_stream to stay stream-consistent with AccumulateGrad.
                    cap_stream.wait_stream(torch.cuda.current_stream(target_device))
                    with torch.cuda.stream(cap_stream):
                        _run_step(aligned)
                    torch.cuda.current_stream(target_device).wait_stream(cap_stream)
            else:
                _run_step(aligned)

        epoch_totals = torch.stack(train_acc).cpu().tolist()
        if not math.isfinite(epoch_totals[wm_idx]):
            raise FloatingPointError("Non-finite wm_total loss encountered during training.")
        if anchor is not None and not math.isfinite(epoch_totals[delta_idx]):
            raise FloatingPointError("Non-finite state_delta_loss encountered during training.")

        denom = float(train_cfg.steps_per_epoch)
        for idx, key in enumerate(loss_keys):
            history[f"train_{key}"].append(float(epoch_totals[idx]) / denom)

        world_model.eval()
        for acc_t in val_acc:
            acc_t.zero_()
        with torch.no_grad():
            for _ in range(train_cfg.val_batches):
                val_aligned = _align_batch_to_device(sample_val_batch(train_cfg.batch_size), target_device)
                if use_val_graph:
                    vsig = _batch_shape_signature(val_aligned)
                    if val_graph is None:
                        val_static_batch = {k: v.clone() for k, v in val_aligned.items()}
                        val_graph_sig = vsig
                        _run_val_step(val_static_batch)
                        val_stream = cap_stream if cap_stream is not None else torch.cuda.Stream(device=target_device)
                        val_stream.wait_stream(torch.cuda.current_stream(target_device))
                        val_graph = torch.cuda.CUDAGraph()
                        with cuda_graph_capture_guard(), torch.cuda.graph(val_graph, stream=val_stream):
                            _run_val_step(val_static_batch)
                        torch.cuda.current_stream(target_device).wait_stream(val_stream)
                    elif vsig == val_graph_sig and val_static_batch is not None:
                        for key, val in val_aligned.items():
                            val_static_batch[key].copy_(val)
                        val_graph.replay()
                    else:
                        _run_val_step(val_aligned)
                else:
                    _run_val_step(val_aligned)

        val_totals = torch.stack(val_acc).cpu().tolist()
        val_denom = float(train_cfg.val_batches)
        val_means = {key: float(val_totals[idx]) / val_denom for idx, key in enumerate(loss_keys)}
        for key in loss_keys:
            history[f"val_{key}"].append(val_means[key])

        if math.isfinite(val_means["wm_total"]) and val_means["wm_total"] < best_wm_val:
            best_wm_val = val_means["wm_total"]
            best_wm_states = {name: _snapshot_state_dict_device(mod) for name, mod in wm_modules.items()}
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1

        if (
            anchor is not None
            and math.isfinite(val_means["state_delta_loss"])
            and val_means["state_delta_loss"] < best_anchor_val
        ):
            best_anchor_val = val_means["state_delta_loss"]
            best_anchor_state = _snapshot_state_dict_device(anchor)

        if epochs_without_improve >= train_cfg.patience:
            break

    if best_wm_states is not None:
        for name, mod in wm_modules.items():
            mod.load_state_dict(best_wm_states[name])
    if anchor is not None and best_anchor_state is not None:
        anchor.load_state_dict(best_anchor_state)

    world_model.eval()
    return history


def fit_value_sensitivity_weights(
    world_model: ValueEnsemble,
    states: Tensor,
    descriptors: Tensor,
    *,
    min_weight_frac: float = 0.10,
    max_samples: int = 4096,
    seed: int = 42,
) -> Tensor:
    """Compute train-only value-gradient state weights E[|dV/ds_j| * obs_std_j] for StateDeltaEnsemble."""
    anchor = world_model.state_delta_anchor
    if anchor is None:
        raise ValueError("fit_value_sensitivity_weights requires world_model.state_delta_anchor.")
    if states.ndim != 2 or states.shape[0] < 1 or states.shape[1] != world_model.state_dim:
        raise ValueError(f"states must have shape [N, {world_model.state_dim}]; got {tuple(states.shape)}.")
    if descriptors.ndim != 2 or descriptors.shape[0] != states.shape[0] or descriptors.shape[1] != world_model.desc_dim:
        raise ValueError(
            f"descriptors must have shape [{states.shape[0]}, {world_model.desc_dim}]; got {tuple(descriptors.shape)}."
        )
    if not (0.0 <= min_weight_frac <= 1.0):
        raise ValueError(f"min_weight_frac must lie in [0, 1]; got {min_weight_frac}.")

    param = next(world_model.parameters())
    device, dtype = param.device, param.dtype
    n_total = int(states.shape[0])
    if n_total > max_samples:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        idx = torch.randperm(n_total, generator=gen)[:max_samples]
        s_sub = states[idx]
        c_sub = descriptors[idx]
    else:
        s_sub = states
        c_sub = descriptors

    was_training = world_model.training
    world_model.eval()
    with torch.enable_grad():
        s_req = s_sub.detach().to(device=device, dtype=dtype).requires_grad_(True)
        c_t = c_sub.detach().to(device=device, dtype=dtype)
        z_t = world_model.encode(s_req, detach=False)
        k = world_model.config.ensemble_size
        v_mean = world_model.predict_values_k(
            z_t.unsqueeze(0).expand(k, -1, -1),
            c_t.unsqueeze(0).expand(k, -1, -1),
        ).mean(dim=0)
        grad_s = torch.autograd.grad(v_mean.sum(), s_req)[0].detach()
    world_model.train(was_training)

    obs_std = anchor.obs_std.to(device=device, dtype=dtype)
    raw_w = (grad_s.abs() * obs_std.unsqueeze(0)).mean(dim=0)
    raw_sum = float(raw_w.sum().item())
    unif = torch.full((world_model.state_dim,), 1.0 / float(world_model.state_dim), device=device, dtype=dtype)
    if not math.isfinite(raw_sum) or raw_sum <= 1e-12:
        weights = unif
    else:
        weights = (1.0 - float(min_weight_frac)) * (raw_w / raw_sum) + float(min_weight_frac) * unif
        weights = weights / weights.sum()
    anchor.set_spread_weights(weights)
    world_model._graph_version += 1
    return anchor.spread_weights.detach().clone()


def save_checkpoint(world_model: ValueEnsemble, path: str | Path) -> Path:
    """Save ValueEnsemble architecture metadata and CPU state dict safely."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dim": world_model.state_dim,
        "action_dim": world_model.action_dim,
        "desc_dim": world_model.desc_dim,
        "aux_dim": world_model.aux_dim,
        "config": asdict(world_model.config),
        "state_dict": _snapshot_state_dict(world_model),
    }
    torch.save(payload, target)
    return target


def load_checkpoint(path: str | Path, device: torch.device) -> ValueEnsemble:
    """Load a saved ValueEnsemble checkpoint onto the requested device."""
    target_device = torch.device(device)
    payload = torch.load(Path(path), map_location=target_device, weights_only=True)
    cfg = WorldModelConfig(**payload["config"])
    model = ValueEnsemble(
        state_dim=int(payload["state_dim"]),
        action_dim=int(payload["action_dim"]),
        desc_dim=int(payload["desc_dim"]),
        aux_dim=int(payload["aux_dim"]),
        config=cfg,
    )
    model.load_state_dict(payload["state_dict"])
    model.to(target_device)
    model.eval()
    return model
