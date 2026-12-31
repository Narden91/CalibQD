"""Online residual dynamics adapters for post-shift world-model correction."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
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
from calibqd.world_model import ValueEnsemble


class ResidualDynamicsAdapter:
    """Rolling-buffer ridge regression patching local state-transition residuals in < 2 ms."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        buffer_size: int = 48,
        min_steps: int = 10,
        ridge_lambda: float = 1e-2,
        delta_std: Tensor | None = None,
        *,
        bias_reg_lambda: float = 0.0,
        bias_clip_sigma: float = 0.0,
        validate_oos_mse: bool = False,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.buffer_size = int(buffer_size)
        self.min_steps = min_steps
        self.ridge_lambda = ridge_lambda
        self.bias_reg_lambda = float(bias_reg_lambda)
        self.bias_clip_sigma = float(bias_clip_sigma)
        self.validate_oos_mse = bool(validate_oos_mse)
        self.last_oos_mse_adp: float | None = None
        self.last_oos_mse_nom: float | None = None
        self._delta_std: Tensor | None = None
        self._delta_std_dev: Tensor | None = None
        self._buf_device: torch.device | None = None
        self._cached_norm_drift_key: tuple[Any, ...] | None = None
        self._cached_norm_drift_val: float = 0.0
        self.set_delta_std(delta_std)

        self._s_buf: Tensor | None = None
        self._a_buf: Tensor | None = None
        self._r_buf: Tensor | None = None
        self._dn_buf: Tensor | None = None
        self._da_buf: Tensor | None = None
        self._count: int = 0
        self._head: int = 0
        self._affine_valid: NDArray[np.bool_] = np.zeros(self.buffer_size, dtype=bool)
        self._rew_valid: NDArray[np.bool_] = np.zeros(self.buffer_size, dtype=bool)
        self._rew_pending: NDArray[np.bool_] = np.zeros(self.buffer_size, dtype=bool)
        self._rew_res_buf: NDArray[np.float64] = np.zeros(self.buffer_size, dtype=np.float64)
        self._raw_rew_buf: NDArray[np.float64] = np.zeros(self.buffer_size, dtype=np.float64)
        self._lazy_wm: ValueEnsemble | None = None

        self._weights: Tensor | None = None
        self._clip_min: Tensor | None = None
        self._clip_max: Tensor | None = None
        self._affine_gain: Tensor | None = None
        self._affine_bias: Tensor | None = None
        self._reward_offset: float = 0.0
        self._dirty = False

    def _ensure_buffers(self, device: torch.device) -> None:
        if self._s_buf is not None:
            return
        self._buf_device = device
        cap = self.buffer_size
        self._s_buf = torch.empty((cap, self.state_dim), device=device, dtype=torch.float32)
        self._a_buf = torch.empty((cap, self.action_dim), device=device, dtype=torch.float32)
        self._r_buf = torch.empty((cap, self.state_dim), device=device, dtype=torch.float32)
        self._dn_buf = torch.empty((cap, self.state_dim), device=device, dtype=torch.float32)
        self._da_buf = torch.empty((cap, self.state_dim), device=device, dtype=torch.float32)
        if self._delta_std is not None:
            self._delta_std_dev = self._delta_std.to(device=device, dtype=torch.float32)

    def _active_slots(self) -> list[int]:
        if self._count == 0:
            return []
        cap = self.buffer_size
        if self._head == 0:
            return list(range(self._count))
        if self._head + self._count <= cap:
            return list(range(self._head, self._head + self._count))
        tail = cap - self._head
        return list(range(self._head, cap)) + list(range(self._count - tail))

    def _chrono_slice(self, buf: Tensor) -> Tensor:
        if self._count == 0:
            return buf[:0]
        if self._head == 0:
            return buf[: self._count]
        cap = self.buffer_size
        if self._head + self._count <= cap:
            return buf[self._head : self._head + self._count]
        tail = cap - self._head
        return torch.cat([buf[self._head :], buf[: self._count - tail]], dim=0)

    def _invalidate_fit(self) -> None:
        self._weights = None
        self._clip_min = None
        self._clip_max = None
        self._affine_gain = None
        self._affine_bias = None
        self._reward_offset = 0.0
        self._cached_norm_drift_key = None

    @property
    def _buffer(self) -> list[tuple[Tensor, Tensor, Tensor]]:
        if self._count == 0 or self._s_buf is None or self._a_buf is None or self._r_buf is None:
            return []
        s_c = self._chrono_slice(self._s_buf)
        a_c = self._chrono_slice(self._a_buf)
        r_c = self._chrono_slice(self._r_buf)
        return [(s_c[i], a_c[i], r_c[i]) for i in range(self._count)]

    def set_delta_std(self, delta_std: Tensor | None) -> None:
        if delta_std is None:
            self._delta_std = None
            self._delta_std_dev = None
            self._cached_norm_drift_key = None
            return
        flat = delta_std.detach().reshape(-1).to(dtype=torch.float32)
        if flat.numel() != self.state_dim:
            raise ValueError(f"delta_std must have {self.state_dim} elements; got {flat.numel()}.")
        if not torch.all(torch.isfinite(flat)):
            raise ValueError("delta_std must contain only finite values.")
        self._delta_std = torch.clamp(flat, min=1e-3).clone()
        self._delta_std_dev = (
            self._delta_std.to(device=self._buf_device, dtype=torch.float32)
            if self._buf_device is not None
            else None
        )
        self._cached_norm_drift_key = None

    def __len__(self) -> int:
        return self._count

    @property
    def is_ready(self) -> bool:
        return self._count >= self.min_steps

    def reset(self) -> None:
        self._count = 0
        self._head = 0
        self._affine_valid.fill(False)
        self._rew_valid.fill(False)
        self._rew_pending.fill(False)
        self._lazy_wm = None
        self.last_oos_mse_adp = None
        self.last_oos_mse_nom = None
        self._invalidate_fit()
        self._dirty = False

    def flush_stale_nominal(self, dyn_norm_threshold: float, min_keep: int = 0) -> int:
        """Drop buffered nominal-like transitions below dyn_norm_threshold while keeping at least min_keep tail steps."""
        n_total = self._count
        if n_total == 0 or self._r_buf is None:
            return 0
        keep_tail = max(int(min_keep), 0)
        r_chr = self._chrono_slice(self._r_buf)
        if self._delta_std is not None:
            ds = (
                self._delta_std_dev
                if self._delta_std_dev is not None and self._delta_std_dev.device == r_chr.device
                else self._delta_std.to(device=r_chr.device, dtype=r_chr.dtype)
            )
            norms = torch.sqrt(torch.mean((r_chr / ds.unsqueeze(0)) ** 2, dim=-1))
        else:
            norms = torch.sqrt(torch.mean(r_chr ** 2, dim=-1))
        keep_mask = norms >= dyn_norm_threshold
        if keep_tail > 0:
            keep_mask[max(0, n_total - keep_tail) :] = True
        if bool(torch.all(keep_mask).item()):
            return 0
        keep_pos = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1).cpu().tolist()

        dropped = n_total - len(keep_pos)
        if dropped <= 0:
            return 0

        n_kept = len(keep_pos)
        if n_kept == 0:
            self.reset()
            return dropped

        assert self._s_buf is not None
        assert self._a_buf is not None
        assert self._dn_buf is not None
        assert self._da_buf is not None
        old_slots = self._active_slots()
        kept_slots = [old_slots[i] for i in keep_pos]
        idx_t = torch.tensor(kept_slots, device=r_chr.device, dtype=torch.long)

        s_new = self._s_buf.index_select(0, idx_t)
        a_new = self._a_buf.index_select(0, idx_t)
        r_new = self._r_buf.index_select(0, idx_t)
        dn_new = self._dn_buf.index_select(0, idx_t)
        da_new = self._da_buf.index_select(0, idx_t)
        aff_new = self._affine_valid[kept_slots].copy()
        rew_v_new = self._rew_valid[kept_slots].copy()
        rew_p_new = self._rew_pending[kept_slots].copy()
        rew_r_new = self._rew_res_buf[kept_slots].copy()
        raw_r_new = self._raw_rew_buf[kept_slots].copy()

        self._s_buf[:n_kept].copy_(s_new)
        self._a_buf[:n_kept].copy_(a_new)
        self._r_buf[:n_kept].copy_(r_new)
        self._dn_buf[:n_kept].copy_(dn_new)
        self._da_buf[:n_kept].copy_(da_new)
        self._affine_valid.fill(False)
        self._rew_valid.fill(False)
        self._rew_pending.fill(False)
        self._affine_valid[:n_kept] = aff_new
        self._rew_valid[:n_kept] = rew_v_new
        self._rew_pending[:n_kept] = rew_p_new
        self._rew_res_buf[:n_kept] = rew_r_new
        self._raw_rew_buf[:n_kept] = raw_r_new
        self._head = 0
        self._count = n_kept

        self._invalidate_fit()
        self._dirty = self._count > 0
        return dropped

    def add(
        self,
        state: Tensor,
        action: Tensor,
        residual_delta: Tensor,
        nom_delta: Tensor | None = None,
        reward_residual: float | None = None,
        *,
        raw_reward: float | None = None,
        world_model: ValueEnsemble | None = None,
        _skip_finite_check: bool = False,
    ) -> None:
        if state.numel() != self.state_dim:
            raise ValueError(f"state must have {self.state_dim} elements; got {state.numel()}.")
        if action.numel() != self.action_dim:
            raise ValueError(f"action must have {self.action_dim} elements; got {action.numel()}.")
        if residual_delta.numel() != self.state_dim:
            raise ValueError(
                f"residual_delta must have {self.state_dim} elements; got {residual_delta.numel()}."
            )
        if nom_delta is not None and nom_delta.numel() != self.state_dim:
            raise ValueError(f"nom_delta must have {self.state_dim} elements; got {nom_delta.numel()}.")

        s_trusted = _skip_finite_check or bool(getattr(state, "_calibqd_finite", False))
        a_trusted = _skip_finite_check or bool(getattr(action, "_calibqd_finite", False))
        r_trusted = _skip_finite_check or bool(getattr(residual_delta, "_calibqd_finite", False))
        nd_trusted = nom_delta is None or _skip_finite_check or bool(getattr(nom_delta, "_calibqd_finite", False))

        s = state.detach().reshape(-1).to(dtype=torch.float32)
        a = action.detach().reshape(-1).to(dtype=torch.float32)
        r = residual_delta.detach().reshape(-1).to(dtype=torch.float32)
        nd = None if nom_delta is None else nom_delta.detach().reshape(-1).to(dtype=torch.float32)

        if not (s_trusted and a_trusted and r_trusted):
            unchecked = [t for t, ok in ((s, s_trusted), (a, a_trusted), (r, r_trusted)) if not ok]
            if len(unchecked) > 1 and all(t.device == unchecked[0].device for t in unchecked):
                cond = torch.isfinite(unchecked[0]).all()
                for t in unchecked[1:]:
                    cond = cond & torch.isfinite(t).all()
                if not bool(cond.item()):
                    raise ValueError(
                        "ResidualDynamicsAdapter.add requires finite state, action, and residual_delta."
                    )
            else:
                if any(not torch.all(torch.isfinite(t)) for t in unchecked):
                    raise ValueError(
                        "ResidualDynamicsAdapter.add requires finite state, action, and residual_delta."
                    )
        if nd is not None and not nd_trusted and not torch.all(torch.isfinite(nd)):
            raise ValueError("ResidualDynamicsAdapter.add requires finite nom_delta.")

        if reward_residual is not None:
            rr = float(reward_residual)
            if not math.isfinite(rr):
                raise ValueError(f"reward_residual must be finite; got {reward_residual}.")
        elif raw_reward is not None:
            raw_r_f = float(raw_reward)
            if not math.isfinite(raw_r_f):
                raise ValueError(f"raw_reward must be finite; got {raw_reward}.")

        self._ensure_buffers(s.device)
        assert self._buf_device is not None
        assert self._s_buf is not None
        assert self._a_buf is not None
        assert self._r_buf is not None
        assert self._dn_buf is not None
        assert self._da_buf is not None
        dev = self._buf_device
        if s.device != dev:
            s = s.to(device=dev)
        if a.device != dev:
            a = a.to(device=dev)
        if r.device != dev:
            r = r.to(device=dev)

        if self._count < self.buffer_size:
            slot = (self._head + self._count) % self.buffer_size
            self._count += 1
        else:
            slot = self._head
            self._head = (self._head + 1) % self.buffer_size

        self._s_buf[slot].copy_(s)
        self._a_buf[slot].copy_(a)
        self._r_buf[slot].copy_(r)

        if nd is not None:
            if nd.device != dev:
                nd = nd.to(device=dev)
            self._dn_buf[slot].copy_(nd)
            self._da_buf[slot].copy_(r + nd)
            self._affine_valid[slot] = True
        else:
            self._affine_valid.fill(False)

        if reward_residual is not None:
            self._rew_res_buf[slot] = float(reward_residual)
            self._rew_valid[slot] = True
            self._rew_pending[slot] = False
        elif raw_reward is not None and world_model is not None:
            self._raw_rew_buf[slot] = float(raw_reward)
            self._rew_valid[slot] = True
            self._rew_pending[slot] = True
            self._lazy_wm = world_model
        else:
            self._rew_valid.fill(False)
            self._rew_pending.fill(False)

        self._dirty = True
        self._cached_norm_drift_key = None

    def _resolve_pending_rewards(self, active_slots: list[int]) -> None:
        pending = [slot for slot in active_slots if self._rew_pending[slot]]
        if not pending or self._lazy_wm is None or self._s_buf is None or self._a_buf is None:
            return
        nom_rs = _eval_nom_r_slots(self._lazy_wm, self._s_buf, self._a_buf, pending)
        for slot, nom_r in zip(pending, nom_rs, strict=True):
            rr = float(self._raw_rew_buf[slot] - nom_r)
            if not math.isfinite(rr):
                raise ValueError(f"Lazy reward_residual is non-finite: {rr}.")
            self._rew_res_buf[slot] = rr
            self._rew_pending[slot] = False

    def _fit_diagonal_affine_tensors(
        self, dn: Tensor, da: Tensor, ds_t: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        da_eff = da
        if (self.bias_reg_lambda > 0.0 or self.bias_clip_sigma > 0.0) and ds_t is not None:
            # Bound extreme outlier residuals before fitting diagonal gain/bias on small buffers.
            res_clamped = torch.clamp(da - dn, -5.0 * ds_t, 5.0 * ds_t)
            da_eff = dn + res_clamped
        dn_mean = dn.mean(dim=0, keepdim=True)
        da_mean = da_eff.mean(dim=0, keepdim=True)
        damp = max(float(self.ridge_lambda), 1.0)
        cov = ((dn - dn_mean) * (da_eff - da_mean)).sum(dim=0)
        var = ((dn - dn_mean) ** 2).sum(dim=0)
        ds2: Tensor | float = (ds_t ** 2) if ds_t is not None else 1.0
        cov_n = cov / ds2
        var_n = var / ds2
        g = torch.clamp((cov_n + damp) / (var_n + damp), 0.2, 1.5)
        b = (da_eff - g.unsqueeze(0) * dn).mean(dim=0)
        if self.bias_reg_lambda > 0.0:
            n_obs = float(dn.shape[0])
            b = b * (n_obs / (n_obs + self.bias_reg_lambda))
        if self.bias_clip_sigma > 0.0 and ds_t is not None:
            lim = self.bias_clip_sigma * ds_t
            b = torch.clamp(b, -lim, lim)
        return g, b

    def fit(self) -> bool:
        """Fit diagonal affine dynamics scaling when nominal deltas are buffered, else ridge residual."""
        if not self.is_ready:
            self._invalidate_fit()
            self._dirty = False
            return False
        if not self._dirty and (self._affine_gain is not None or self._weights is not None):
            return True

        active_slots = self._active_slots()
        if all(self._rew_valid[slot] for slot in active_slots):
            if any(self._rew_pending[slot] for slot in active_slots):
                self._resolve_pending_rewards(active_slots)
            n_rew = len(active_slots)
            mean_rr = float(sum(float(self._rew_res_buf[slot]) for slot in active_slots) / n_rew)
            shrink = n_rew / (n_rew + float(self.ridge_lambda))
            self._reward_offset = float(max(min(shrink * mean_rr, 20.0), -20.0))
        else:
            self._reward_offset = 0.0

        assert self._s_buf is not None
        assert self._a_buf is not None
        assert self._r_buf is not None
        assert self._dn_buf is not None
        assert self._da_buf is not None
        if all(self._affine_valid[slot] for slot in active_slots):
            dn = self._chrono_slice(self._dn_buf)
            da = self._chrono_slice(self._da_buf)
            ds_t: Tensor | None = None
            if self._delta_std is not None:
                ds_t = (
                    self._delta_std_dev
                    if self._delta_std_dev is not None and self._delta_std_dev.device == dn.device
                    else self._delta_std.to(device=dn.device, dtype=dn.dtype)
                )
            if self.validate_oos_mse:
                n_obs = int(dn.shape[0])
                n_val = max(2, n_obs // 4)
                n_tr = n_obs - n_val
                if n_tr < 3 or n_val < 2:
                    self._invalidate_fit()
                    self._dirty = False
                    return False
                g_tr, b_tr = self._fit_diagonal_affine_tensors(dn[:n_tr], da[:n_tr], ds_t)
                dn_val = dn[n_tr:]
                da_val = da[n_tr:]
                inv_ds: Tensor | float = (1.0 / ds_t.unsqueeze(0)) if ds_t is not None else 1.0
                mse_nom = float((((da_val - dn_val) * inv_ds) ** 2).mean().item())
                mse_adp = float((((da_val - (g_tr.unsqueeze(0) * dn_val + b_tr.unsqueeze(0))) * inv_ds) ** 2).mean().item())
                self.last_oos_mse_nom = mse_nom
                self.last_oos_mse_adp = mse_adp
                if not (math.isfinite(mse_adp) and math.isfinite(mse_nom) and mse_adp < mse_nom):
                    self._invalidate_fit()
                    self._dirty = False
                    return False
            g, b = self._fit_diagonal_affine_tensors(dn, da, ds_t)
            self._affine_gain = g
            self._affine_bias = b
            self._weights = None
            self._clip_min = None
            self._clip_max = None
            self._dirty = False
            return True

        self._affine_gain = None
        self._affine_bias = None
        states = self._chrono_slice(self._s_buf)
        actions = self._chrono_slice(self._a_buf)
        targets = self._chrono_slice(self._r_buf)
        ones = torch.ones((states.shape[0], 1), device=states.device, dtype=states.dtype)
        features = torch.cat([states, actions, ones], dim=-1)

        dim = features.shape[1]
        in_dim = self.state_dim + self.action_dim
        # Strongly damp underdetermined early buffers (< 2*(Ds+Da)) so MPPI cannot exploit linear extrapolation.
        effective_lambda = max(self.ridge_lambda, 10.0) if self._count < 2 * in_dim else self.ridge_lambda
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
        weights = (
            self._weights
            if self._weights.device == state.device and self._weights.dtype == state.dtype
            else self._weights.to(device=state.device, dtype=state.dtype)
        )
        delta = features @ weights
        if self._clip_min is not None and self._clip_max is not None:
            clip_min = (
                self._clip_min
                if self._clip_min.device == delta.device and self._clip_min.dtype == delta.dtype
                else self._clip_min.to(device=delta.device, dtype=delta.dtype)
            )
            clip_max = (
                self._clip_max
                if self._clip_max.device == delta.device and self._clip_max.dtype == delta.dtype
                else self._clip_max.to(device=delta.device, dtype=delta.dtype)
            )
            delta = torch.clamp(delta, min=clip_min, max=clip_max)
        return delta

    def static_mlp_buffers(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None:
        """Return (W1, b1, W2, b2, in_mean, in_std, out_scale, clip_half) if supported for static CUDA graphs."""
        return None

    def apply_dynamics_correction(self, deltas: Tensor, state: Tensor, action: Tensor) -> Tensor:
        if self._dirty:
            self.fit()
        if self._affine_gain is not None and self._affine_bias is not None:
            g = (
                self._affine_gain
                if self._affine_gain.device == deltas.device and self._affine_gain.dtype == deltas.dtype
                else self._affine_gain.to(device=deltas.device, dtype=deltas.dtype)
            )
            b = (
                self._affine_bias
                if self._affine_bias.device == deltas.device and self._affine_bias.dtype == deltas.dtype
                else self._affine_bias.to(device=deltas.device, dtype=deltas.dtype)
            )
            return g * deltas + b
        return deltas + self.predict_correction(state, action)

    def predict_reward_offset(self) -> float:
        if not self.is_ready or self._count == 0:
            return 0.0
        if self._dirty:
            self.fit()
        return float(self._reward_offset)

    def normalized_drift(self, delta_std: Tensor | None = None) -> float:
        """Dimensionless RMS prediction residual over the active buffer for terminal value discounting."""
        if not self.is_ready or self._count == 0 or self._r_buf is None:
            return 0.0
        cache_key: tuple[Any, ...] = (
            (None,)
            if delta_std is None
            else (id(delta_std), delta_std.data_ptr(), delta_std.device, delta_std.dtype)
        )
        if self._cached_norm_drift_key == cache_key:
            return self._cached_norm_drift_val
        residuals = self._chrono_slice(self._r_buf)
        if delta_std is not None:
            d_std = torch.clamp(
                delta_std.detach().to(device=residuals.device, dtype=residuals.dtype).reshape(self.state_dim),
                min=1e-6,
            )
            residuals = residuals / d_std
        val = float(torch.sqrt(torch.mean(residuals ** 2)).item())
        self._cached_norm_drift_key = cache_key
        self._cached_norm_drift_val = val
        return val


class CoupledFeatureRidgeAdapter(ResidualDynamicsAdapter):
    """Closed-form coupled nonlinear ridge adapter compatible with static-buffer CUDA Graphs.

    Projects standardized [state, action] through a fixed deterministic SiLU feature layer and
    solves a tiny (H+1)x(H+1) regularized ridge system in <0.2 ms with zero autograd overhead.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        buffer_size: int = 48,
        min_steps: int = 10,
        ridge_lambda: float = 10.0,
        delta_std: Tensor | None = None,
        *,
        hidden_dim: int = 32,
        bias_reg_lambda: float = 2.0,
        clip_sigma: float = 2.5,
        seed: int = 42,
    ) -> None:
        if hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4; got {hidden_dim}.")
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            buffer_size=buffer_size,
            min_steps=min_steps,
            ridge_lambda=ridge_lambda,
            delta_std=delta_std,
            bias_reg_lambda=bias_reg_lambda,
            bias_clip_sigma=clip_sigma,
        )
        self.hidden_dim = int(hidden_dim)
        self.clip_sigma = float(clip_sigma)
        self.seed = int(seed)
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        in_dim = self.state_dim + self.action_dim
        scale = 1.0 / math.sqrt(float(in_dim))
        self._w1_cpu = torch.empty((self.hidden_dim, in_dim), dtype=torch.float32).normal_(
            0.0, scale, generator=gen
        )
        self._b1_cpu = torch.empty((self.hidden_dim,), dtype=torch.float32).uniform_(
            -0.5, 0.5, generator=gen
        )
        self._w1: Tensor | None = None
        self._b1: Tensor | None = None
        self._w2: Tensor | None = None
        self._b2: Tensor | None = None
        self._in_mean: Tensor | None = None
        self._in_std: Tensor | None = None
        self._out_scale: Tensor | None = None
        self._clip_half: Tensor | None = None
        self._fit_ready: bool = False

    def _invalidate_fit(self) -> None:
        super()._invalidate_fit()
        self._fit_ready = False

    def reset(self) -> None:
        super().reset()
        self._w2 = None
        self._b2 = None
        self._in_mean = None
        self._in_std = None
        self._out_scale = None
        self._clip_half = None
        self._fit_ready = False

    def fit(self) -> bool:
        if not self.is_ready:
            self._invalidate_fit()
            self._dirty = False
            return False
        if not self._dirty and self._fit_ready and self._w2 is not None:
            return True

        active_slots = self._active_slots()
        if all(self._rew_valid[slot] for slot in active_slots):
            if any(self._rew_pending[slot] for slot in active_slots):
                self._resolve_pending_rewards(active_slots)
            n_rew = len(active_slots)
            mean_rr = float(sum(float(self._rew_res_buf[slot]) for slot in active_slots) / n_rew)
            shrink = n_rew / (n_rew + float(self.ridge_lambda))
            self._reward_offset = float(max(min(shrink * mean_rr, 20.0), -20.0))
        else:
            self._reward_offset = 0.0

        assert self._s_buf is not None
        assert self._a_buf is not None
        assert self._r_buf is not None
        self._affine_gain = None
        self._affine_bias = None
        self._weights = None
        self._clip_min = None
        self._clip_max = None

        states = self._chrono_slice(self._s_buf).detach()
        actions = self._chrono_slice(self._a_buf).detach()
        targets = self._chrono_slice(self._r_buf).detach()
        device, dtype = states.device, states.dtype

        if self._w1 is None or self._w1.device != device or self._w1.dtype != dtype:
            self._w1 = self._w1_cpu.to(device=device, dtype=dtype)
            self._b1 = self._b1_cpu.to(device=device, dtype=dtype)
        assert self._w1 is not None
        assert self._b1 is not None

        x_raw = torch.cat([states, actions], dim=-1)
        in_mean = x_raw.mean(dim=0)
        in_std = torch.clamp(x_raw.std(dim=0, unbiased=False), min=1e-2)
        x_norm = torch.clamp((x_raw - in_mean) / in_std, -10.0, 10.0)
        phi = F.silu(F.linear(x_norm, self._w1, self._b1))
        ones = torch.ones((phi.shape[0], 1), device=device, dtype=dtype)
        design = torch.cat([phi, ones], dim=-1)

        if self._delta_std is not None:
            out_scale = torch.clamp(
                self._delta_std.detach().to(device=device, dtype=dtype).reshape(self.state_dim),
                min=1e-4,
            )
            clip_half = self.clip_sigma * out_scale
        else:
            out_scale = torch.clamp(targets.std(dim=0, unbiased=False), min=1e-3)
            clip_half = torch.clamp(self.clip_sigma * targets.abs().max(dim=0).values, min=1e-2)
        y_norm = torch.clamp(targets / out_scale, -5.0, 5.0)

        lam = max(float(self.ridge_lambda), 1.0)
        reg = torch.full((self.hidden_dim + 1,), lam, device=device, dtype=dtype)
        reg[-1] = max(self.bias_reg_lambda, 2.0)
        gram = design.T @ design + torch.diag(reg)
        sol = torch.linalg.solve(gram, design.T @ y_norm)  # [H+1, Ds]
        self._w2 = sol[:-1].T.contiguous().detach()  # [Ds, H]
        self._b2 = sol[-1].contiguous().detach()  # [Ds]
        self._in_mean = in_mean.detach()
        self._in_std = in_std.detach()
        self._out_scale = out_scale.detach()
        self._clip_half = clip_half.detach()
        self._fit_ready = True
        self._dirty = False
        return True

    def static_mlp_buffers(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None:
        if self._dirty:
            self.fit()
        if (
            not self._fit_ready
            or self._w1 is None
            or self._b1 is None
            or self._w2 is None
            or self._b2 is None
            or self._in_mean is None
            or self._in_std is None
            or self._out_scale is None
            or self._clip_half is None
        ):
            return None
        return (
            self._w1,
            self._b1,
            self._w2,
            self._b2,
            self._in_mean,
            self._in_std,
            self._out_scale,
            self._clip_half,
        )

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
        bufs = self.static_mlp_buffers()
        if bufs is None:
            return torch.zeros_like(state)
        w1, b1, w2, b2, in_mean, in_std, out_scale, clip_half = bufs
        dev, dt = w1.device, w1.dtype
        s_in = state if (state.device == dev and state.dtype == dt) else state.to(device=dev, dtype=dt)
        a_in = action if (action.device == dev and action.dtype == dt) else action.to(device=dev, dtype=dt)
        with torch.no_grad():
            x_raw = torch.cat([s_in, a_in], dim=-1)
            x_norm = torch.clamp((x_raw - in_mean) / in_std, -10.0, 10.0)
            h_act = F.silu(F.linear(x_norm, w1, b1))
            delta = F.linear(h_act, w2, b2) * out_scale
            delta = torch.clamp(delta, -clip_half, clip_half)
        if delta.device != state.device or delta.dtype != state.dtype:
            delta = delta.to(device=state.device, dtype=state.dtype)
        return delta


class OnlineSGDDynamicsAdapter(ResidualDynamicsAdapter):
    """Online residual-MLP dynamics adapter trained via multi-step AdamW on the rolling buffer.

    Benchmarks diagonal-affine ridge adaptation against a richer nonlinear online dynamics adapter
    sharing the exact same rolling transition buffer and bounded-rollout safety clamp.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        buffer_size: int = 48,
        min_steps: int = 10,
        ridge_lambda: float = 1e-2,
        delta_std: Tensor | None = None,
        *,
        hidden_dim: int = 32,
        lr: float = 3e-3,
        steps_per_fit: int = 4,
        weight_decay: float = 1e-3,
        grad_clip: float = 5.0,
        seed: int = 42,
    ) -> None:
        if hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4; got {hidden_dim}.")
        if lr <= 0.0 or not math.isfinite(lr):
            raise ValueError(f"lr must be finite and > 0; got {lr}.")
        if steps_per_fit < 1:
            raise ValueError(f"steps_per_fit must be >= 1; got {steps_per_fit}.")
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            buffer_size=buffer_size,
            min_steps=min_steps,
            ridge_lambda=ridge_lambda,
            delta_std=delta_std,
        )
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.steps_per_fit = int(steps_per_fit)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self.seed = int(seed)
        self._net: nn.Sequential | None = None
        self._opt: torch.optim.Optimizer | None = None
        self._in_mean: Tensor | None = None
        self._in_std: Tensor | None = None
        self._out_scale: Tensor | None = None
        self._clip_half: Tensor | None = None
        self._fit_ready: bool = False

    def _build_net(self, device: torch.device, dtype: torch.dtype) -> nn.Sequential:
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        in_dim = self.state_dim + self.action_dim
        l1 = nn.Linear(in_dim, self.hidden_dim)
        l2 = nn.Linear(self.hidden_dim, self.state_dim)
        with torch.no_grad():
            bound = 1.0 / math.sqrt(in_dim)
            l1.weight.uniform_(-bound, bound, generator=gen)
            l1.bias.zero_()
            l2.weight.zero_()
            l2.bias.zero_()
        return nn.Sequential(l1, nn.SiLU(), l2).to(device=device, dtype=dtype)

    def _invalidate_fit(self) -> None:
        super()._invalidate_fit()
        self._fit_ready = False

    def reset(self) -> None:
        super().reset()
        self._net = None
        self._opt = None
        self._in_mean = None
        self._in_std = None
        self._out_scale = None
        self._clip_half = None
        self._fit_ready = False

    def fit(self) -> bool:
        """Update the residual MLP on the active chronological rolling buffer via online AdamW."""
        if not self.is_ready:
            self._invalidate_fit()
            self._dirty = False
            return False
        if not self._dirty and self._fit_ready and self._net is not None:
            return True

        active_slots = self._active_slots()
        if all(self._rew_valid[slot] for slot in active_slots):
            if any(self._rew_pending[slot] for slot in active_slots):
                self._resolve_pending_rewards(active_slots)
            n_rew = len(active_slots)
            mean_rr = float(sum(float(self._rew_res_buf[slot]) for slot in active_slots) / n_rew)
            shrink = n_rew / (n_rew + float(self.ridge_lambda))
            self._reward_offset = float(max(min(shrink * mean_rr, 20.0), -20.0))
        else:
            self._reward_offset = 0.0

        assert self._s_buf is not None
        assert self._a_buf is not None
        assert self._r_buf is not None
        # Disable diagonal-affine fast paths so rollout callers invoke apply_dynamics_correction().
        self._affine_gain = None
        self._affine_bias = None
        self._weights = None
        self._clip_min = None
        self._clip_max = None

        states = self._chrono_slice(self._s_buf).detach()
        actions = self._chrono_slice(self._a_buf).detach()
        targets = self._chrono_slice(self._r_buf).detach()
        device, dtype = states.device, states.dtype

        x_raw = torch.cat([states, actions], dim=-1)
        in_mean = x_raw.mean(dim=0)
        in_std = torch.clamp(x_raw.std(dim=0, unbiased=False), min=1e-2)
        x_norm = torch.clamp((x_raw - in_mean) / in_std, -10.0, 10.0)

        if self._delta_std is not None:
            out_scale = torch.clamp(
                self._delta_std.detach().to(device=device, dtype=dtype).reshape(self.state_dim),
                min=1e-4,
            )
            clip_half = 2.5 * out_scale
        else:
            out_scale = torch.clamp(targets.std(dim=0, unbiased=False), min=1e-3)
            clip_half = torch.clamp(2.5 * targets.abs().max(dim=0).values, min=1e-2)
        y_norm = torch.clamp(targets / out_scale, -5.0, 5.0)

        if self._net is None:
            self._net = self._build_net(device, dtype)
            self._opt = torch.optim.AdamW(
                self._net.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
        else:
            first_p = next(self._net.parameters())
            if first_p.device != device or first_p.dtype != dtype:
                self._net = self._net.to(device=device, dtype=dtype)
                self._opt = torch.optim.AdamW(
                    self._net.parameters(), lr=self.lr, weight_decay=self.weight_decay
                )

        assert self._opt is not None
        with torch.enable_grad():
            for _ in range(self.steps_per_fit):
                self._opt.zero_grad(set_to_none=True)
                pred = self._net(x_norm)
                loss = torch.mean((pred - y_norm) ** 2)
                loss.backward()
                nn.utils.clip_grad_norm_(self._net.parameters(), self.grad_clip)
                self._opt.step()

        self._in_mean = in_mean.detach()
        self._in_std = in_std.detach()
        self._out_scale = out_scale.detach()
        self._clip_half = clip_half.detach()
        self._fit_ready = True
        self._dirty = False
        return True

    def static_mlp_buffers(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None:
        """Expose static MLP weights and norm buffers for CUDA-Graphed rollout evaluation."""
        if self._dirty:
            self.fit()
        if (
            not self._fit_ready
            or self._net is None
            or self._in_mean is None
            or self._in_std is None
            or self._out_scale is None
            or self._clip_half is None
        ):
            return None
        l1 = self._net[0]
        l2 = self._net[2]
        assert isinstance(l1, nn.Linear)
        assert isinstance(l2, nn.Linear)
        return (
            l1.weight.detach(),
            l1.bias.detach(),
            l2.weight.detach(),
            l2.bias.detach(),
            self._in_mean,
            self._in_std,
            self._out_scale,
            self._clip_half,
        )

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
        if (
            not self._fit_ready
            or self._net is None
            or self._in_mean is None
            or self._in_std is None
            or self._out_scale is None
            or self._clip_half is None
        ):
            return torch.zeros_like(state)

        p = next(self._net.parameters())
        dev, dt = p.device, p.dtype
        s_in = state if (state.device == dev and state.dtype == dt) else state.to(device=dev, dtype=dt)
        a_in = action if (action.device == dev and action.dtype == dt) else action.to(device=dev, dtype=dt)
        with torch.no_grad():
            x_raw = torch.cat([s_in, a_in], dim=-1)
            x_norm = torch.clamp((x_raw - self._in_mean) / self._in_std, -10.0, 10.0)
            delta = self._net(x_norm) * self._out_scale
            delta = torch.clamp(delta, -self._clip_half, self._clip_half)
        if delta.device != state.device or delta.dtype != state.dtype:
            delta = delta.to(device=state.device, dtype=state.dtype)
        return delta


def _eval_nom_r_slots(
    world_model: ValueEnsemble,
    s_buf: Tensor,
    a_buf: Tensor,
    slots: list[int],
) -> list[float]:
    """Compute exact nominal reward predictions for pending ring-buffer slots in one batched pass."""
    if not slots:
        return []
    wm_device, wm_dtype = _world_model_device_dtype(world_model)
    k = world_model.config.ensemble_size
    if len(slots) == 1 and _can_use_cuda_graph(wm_device, wm_dtype, world_model):
        cache = _get_wm_graph_cache(world_model)
        key = ("obs_nom_r", _module_graph_version(world_model), wm_device, wm_dtype)
        runner = cache.get(key)
        if runner is None:
            buf_s = torch.zeros((1, world_model.state_dim), device=wm_device, dtype=wm_dtype)
            buf_a = torch.zeros((1, world_model.action_dim), device=wm_device, dtype=wm_dtype)
            buf_r = torch.zeros((), device=wm_device, dtype=wm_dtype)

            def _body() -> None:
                z_k = world_model.encode_k(buf_s, detach=True)
                a_k = buf_a.unsqueeze(0).expand(k, -1, -1)
                buf_r.copy_(world_model.predict_rewards_k(z_k, a_k).mean())

            graph = _capture_cuda_graph(wm_device, _body)
            runner = (graph, buf_s, buf_a, buf_r)
            cache[key] = runner
        graph, buf_s, buf_a, buf_r = runner
        idx = slots[0]
        buf_s[0].copy_(s_buf[idx])
        buf_a[0].copy_(a_buf[idx])
        graph.replay()
        return [float(buf_r.item())]

    idx_t = torch.as_tensor(slots, device=s_buf.device, dtype=torch.long)
    s_batch = s_buf.index_select(0, idx_t).to(device=wm_device, dtype=wm_dtype)
    a_batch = a_buf.index_select(0, idx_t).to(device=wm_device, dtype=wm_dtype)
    z_k = world_model.encode_k(s_batch, detach=True)
    a_k = a_batch.unsqueeze(0).expand(k, -1, -1)
    r_mean = world_model.predict_rewards_k(z_k, a_k).mean(dim=0)
    return [float(v) for v in r_mean.cpu().tolist()]


@torch.no_grad()
def _observe_dyn_step_fast(
    world_model: ValueEnsemble,
    s: Tensor,
    a: Tensor,
    ns: Tensor,
) -> tuple[Tensor, Tensor, float | None, bool]:
    """Compute (residual, nom_delta, step_rmse_or_None, all_finite) with a B=1 CUDAGraph when eligible."""
    anchor = world_model.state_delta_anchor
    if anchor is None:
        nom_delta = torch.zeros_like(s)
        residual = ns - s
        return residual, nom_delta, None, True

    wm_device, wm_dtype = _world_model_device_dtype(world_model)
    if _can_use_cuda_graph(wm_device, wm_dtype, world_model, anchor):
        cache = _get_wm_graph_cache(world_model)
        key = ("obs_dyn", _module_graph_version(world_model), wm_device, wm_dtype)
        runner = cache.get(key)
        if runner is None:
            buf_s = torch.zeros((1, world_model.state_dim), device=wm_device, dtype=wm_dtype)
            buf_a = torch.zeros((1, world_model.action_dim), device=wm_device, dtype=wm_dtype)
            buf_ns = torch.zeros((1, world_model.state_dim), device=wm_device, dtype=wm_dtype)
            buf_res = torch.zeros((world_model.state_dim,), device=wm_device, dtype=wm_dtype)
            buf_nom = torch.zeros((world_model.state_dim,), device=wm_device, dtype=wm_dtype)
            buf_meta = torch.zeros((2,), device=wm_device, dtype=wm_dtype)
            host_meta = torch.empty((2,), dtype=wm_dtype, pin_memory=True)

            def _body() -> None:
                nom_d = _predict_mean_delta(anchor, buf_s, buf_a).squeeze(0)
                res_d = (buf_ns.squeeze(0) - buf_s.squeeze(0)) - nom_d
                rmse = ((res_d / anchor.delta_std) ** 2).mean().sqrt()
                ok = (
                    torch.isfinite(buf_s).all()
                    & torch.isfinite(buf_a).all()
                    & torch.isfinite(buf_ns).all()
                    & torch.isfinite(res_d).all()
                    & torch.isfinite(nom_d).all()
                ).to(dtype=wm_dtype)
                buf_res.copy_(res_d)
                buf_nom.copy_(nom_d)
                buf_meta[0].copy_(rmse)
                buf_meta[1].copy_(ok)

            graph = _capture_cuda_graph(wm_device, _body)
            runner = (graph, buf_s, buf_a, buf_ns, buf_res, buf_nom, buf_meta, host_meta)
            cache[key] = runner

        graph, buf_s, buf_a, buf_ns, buf_res, buf_nom, buf_meta, host_meta = runner
        buf_s[0].copy_(s)
        buf_a[0].copy_(a)
        buf_ns[0].copy_(ns)
        graph.replay()
        host_meta.copy_(buf_meta, non_blocking=False)
        return buf_res, buf_nom, float(host_meta[0].item()), bool(float(host_meta[1].item()) >= 0.5)

    residual, nom_delta = compute_state_delta_residual_and_nominal(world_model, s, a, ns)
    delta_std = anchor.delta_std.to(device=residual.device, dtype=residual.dtype)
    step_rmse_f = float(((residual / delta_std) ** 2).mean().sqrt().item())
    in_ok = True
    for tensor in (s, a, ns):
        if not getattr(tensor, "_calibqd_finite", False) and not bool(torch.isfinite(tensor).all().item()):
            in_ok = False
            break
    ok = in_ok and math.isfinite(step_rmse_f) and bool(torch.isfinite(nom_delta).all().item())
    return residual, nom_delta, step_rmse_f, ok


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
        a_dev, a_dt = _module_device_dtype(world_model.state_delta_anchor)
        s_in = (
            s.unsqueeze(0)
            if a_dev is None or (s.device == a_dev and s.dtype == a_dt)
            else s.to(device=a_dev, dtype=a_dt).unsqueeze(0)
        )
        a_in = (
            a.unsqueeze(0)
            if a_dev is None or (a.device == a_dev and a.dtype == a_dt)
            else a.to(device=a_dev, dtype=a_dt).unsqueeze(0)
        )
        nom_delta = _predict_mean_delta(world_model.state_delta_anchor, s_in, a_in).squeeze(0)
        if nom_delta.device != wm_device or nom_delta.dtype != wm_dtype:
            nom_delta = nom_delta.to(device=wm_device, dtype=wm_dtype)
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
