"""Three-tier online dual-process controller with rolling ridge-adapted RA-MPPI."""

from __future__ import annotations

import math
import time
import weakref
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from torch import Tensor

from calibqd.config import AgentConfig
from calibqd.conformal import MondrianEnsembleCalibrator
from calibqd.policy import LatentActor
from calibqd.world_model import ValueEnsemble, cuda_graph_capture_guard

_MAX_EVAL_GRAPH_CACHE_ENTRIES = 24


def _world_model_device_dtype(world_model: ValueEnsemble) -> tuple[torch.device, torch.dtype]:
    obs_mean = getattr(world_model, "obs_mean", None)
    if isinstance(obs_mean, Tensor):
        return obs_mean.device, obs_mean.dtype
    wm_param = next(world_model.parameters(), None)
    if wm_param is not None:
        return wm_param.device, wm_param.dtype
    wm_buf = next(world_model.buffers(), None)
    if wm_buf is not None:
        return wm_buf.device, wm_buf.dtype
    return torch.device("cpu"), torch.float32


def _module_device_dtype(module: nn.Module) -> tuple[torch.device | None, torch.dtype | None]:
    obs_mean = getattr(module, "obs_mean", None)
    if isinstance(obs_mean, Tensor):
        return obs_mean.device, obs_mean.dtype
    p = next(module.parameters(), None)
    if p is not None:
        return p.device, p.dtype
    b = next(module.buffers(), None)
    if b is not None:
        return b.device, b.dtype
    return None, None


def _module_graph_version(module: Any) -> int:
    return int(getattr(module, "_graph_version", 0)) if module is not None else 0


def _predict_mean_delta(anchor: Any, state: Tensor, action: Tensor) -> Tensor:
    fn = getattr(anchor, "predict_mean_delta", None)
    if fn is not None:
        return fn(state, action)
    mean_delta, _ = anchor.predict_stats(state, action)
    return mean_delta


def _table_dyn_median(table: Any, pred_return: float, stratum_dyn_errs: Any) -> float | None:
    fn = getattr(table, "dyn_median_for_pred", None)
    if fn is not None:
        return fn(pred_return)
    if stratum_dyn_errs is not None and stratum_dyn_errs.size > 0:
        return float(np.median(stratum_dyn_errs))
    return None


def _table_dyn_q80(table: Any, pred_return: float, stratum_dyn_errs: Any) -> float | None:
    fn = getattr(table, "dyn_q80_for_pred", None)
    if fn is not None:
        return fn(pred_return)
    if stratum_dyn_errs is not None and stratum_dyn_errs.size > 0:
        return float(np.quantile(stratum_dyn_errs, 0.80))
    return None


def _table_cal_dyn_median(table: Any) -> float:
    cached = getattr(table, "cal_dyn_median", None)
    if cached is not None:
        return float(cached)
    errs = getattr(table, "cal_dyn_errs", None)
    if errs is not None and errs.size > 0:
        return float(np.median(errs))
    return 0.0


def _can_use_cuda_graph(device: torch.device, dtype: torch.dtype, *modules: Any) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available() or torch.is_grad_enabled():
        return False
    for mod in modules:
        if mod is None:
            continue
        if getattr(mod, "training", False):
            return False
        if isinstance(mod, nn.Module):
            m_dev, m_dt = _module_device_dtype(mod)
            if m_dev is not None and (m_dev != device or m_dt != dtype):
                return False
    return True


def _capture_cuda_graph(
    device: torch.device,
    fn: Callable[[], None],
    *,
    warmup_iters: int = 2,
) -> torch.cuda.CUDAGraph:
    capture_stream = torch.cuda.Stream(device=device)
    capture_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(capture_stream):
        for _ in range(warmup_iters):
            fn()
    torch.cuda.current_stream(device).wait_stream(capture_stream)
    graph = torch.cuda.CUDAGraph()
    with cuda_graph_capture_guard(), torch.cuda.graph(graph, stream=capture_stream):
        fn()
    return graph


def _get_wm_graph_cache(world_model: ValueEnsemble) -> dict[Any, Any]:
    cache = getattr(world_model, "_eval_graph_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        world_model._eval_graph_cache = cache
    if len(cache) >= _MAX_EVAL_GRAPH_CACHE_ENTRIES:
        cache.clear()
    return cache


def _validate_flat_finite_no_transfer(tensor: Tensor, expected_dim: int, name: str) -> None:
    is_trusted = bool(getattr(tensor, "_calibqd_finite", False))
    flat = tensor.detach().reshape(-1)
    if flat.numel() != expected_dim:
        raise ValueError(f"{name} must have {expected_dim} elements; got {flat.numel()}.")
    if not is_trusted and not torch.all(torch.isfinite(flat)):
        raise ValueError(f"{name} must contain only finite values.")


def _align_flat_tensor(
    tensor: Tensor,
    expected_dim: int,
    name: str,
    device: torch.device,
    dtype: torch.dtype,
    *,
    require_finite: bool = False,
) -> Tensor:
    is_trusted = bool(getattr(tensor, "_calibqd_finite", False))
    flat = tensor.detach().reshape(-1)
    if flat.numel() != expected_dim:
        raise ValueError(f"{name} must have {expected_dim} elements; got {flat.numel()}.")
    if require_finite and not is_trusted and not torch.all(torch.isfinite(flat)):
        raise ValueError(f"{name} must contain only finite values.")
    out = flat if (flat.device == device and flat.dtype == dtype) else flat.to(device=device, dtype=dtype)
    if (is_trusted or require_finite) and out is not tensor:
        out._calibqd_finite = True  # type: ignore[attr-defined]
    return out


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
        delta_std: Tensor | None = None,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.buffer_size = int(buffer_size)
        self.min_steps = min_steps
        self.ridge_lambda = ridge_lambda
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
        self._invalidate_fit()
        self._dirty = False

    def flush_before(self, keep_last: int = 0) -> None:
        """Drop older pre-shift samples, keeping at most the most recent keep_last transitions."""
        keep = max(int(keep_last), 0)
        if keep == 0:
            self.reset()
            return
        prev_len = self._count
        if prev_len <= keep:
            return
        drop = prev_len - keep
        slots = self._active_slots()
        for slot in slots[:drop]:
            self._affine_valid[slot] = False
            self._rew_valid[slot] = False
            self._rew_pending[slot] = False
        self._head = (self._head + drop) % self.buffer_size
        self._count = keep
        self._invalidate_fit()
        self._dirty = self._count > 0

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
        keep_list = keep_mask.cpu().tolist()
        keep_pos = [idx for idx, flag in enumerate(keep_list) if flag]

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
            dn_mean = dn.mean(dim=0, keepdim=True)
            da_mean = da.mean(dim=0, keepdim=True)
            damp = max(float(self.ridge_lambda), 1.0)
            cov = ((dn - dn_mean) * (da - da_mean)).sum(dim=0)
            var = ((dn - dn_mean) ** 2).sum(dim=0)
            if self._delta_std is not None:
                ds = (
                    self._delta_std_dev
                    if self._delta_std_dev is not None and self._delta_std_dev.device == dn.device
                    else self._delta_std.to(device=dn.device, dtype=dn.dtype)
                )
                ds2: Tensor | float = ds ** 2
            else:
                ds2 = 1.0
            cov_n = cov / ds2
            var_n = var / ds2
            g = torch.clamp((cov_n + damp) / (var_n + damp), 0.2, 1.5)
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


@torch.no_grad()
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
    in_ok = bool((torch.isfinite(s).all() & torch.isfinite(a).all() & torch.isfinite(ns).all()).item())
    ok = in_ok and math.isfinite(step_rmse_f) and bool(torch.isfinite(nom_delta).all().item())
    return residual, nom_delta, step_rmse_f, ok


@torch.no_grad()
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


@torch.no_grad()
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
) -> tuple[Any, ...]:
    """Return cached exact-order CUDAGraph runner for one full MPPI iteration (noise sampled outside)."""
    anchor = world_model.state_delta_anchor
    assert anchor is not None
    cache = _get_wm_graph_cache(world_model)
    key = ("mppi_step", _module_graph_version(world_model), samples, horizon, gamma_f, wm_device, wm_dtype)
    runner = cache.get(key)
    if runner is not None:
        return runner

    k = world_model.config.ensemble_size
    buf_s = torch.zeros((world_model.state_dim,), device=wm_device, dtype=wm_dtype)
    buf_desc = torch.zeros((world_model.desc_dim,), device=wm_device, dtype=wm_dtype)
    buf_mean = torch.zeros((horizon, world_model.action_dim), device=wm_device, dtype=wm_dtype)
    buf_std = torch.full((horizon, world_model.action_dim), 0.5, device=wm_device, dtype=wm_dtype)
    buf_noise = torch.zeros((samples, horizon, world_model.action_dim), device=wm_device, dtype=wm_dtype)
    buf_prior = torch.zeros((horizon, world_model.action_dim), device=wm_device, dtype=wm_dtype)
    buf_g = torch.ones((world_model.state_dim,), device=wm_device, dtype=wm_dtype)
    buf_b = torch.zeros((world_model.state_dim,), device=wm_device, dtype=wm_dtype)
    # [scale, pw, beta, lam_v, mppi_temp, min_std, max_std]
    buf_scalars = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.5, 0.05, 1.0], device=wm_device, dtype=wm_dtype)
    const_neg_inf = torch.full((samples,), -1e9, device=wm_device, dtype=wm_dtype)
    const_one = torch.ones((), device=wm_device, dtype=wm_dtype)
    const_ones_g = torch.ones((world_model.state_dim,), device=wm_device, dtype=wm_dtype)
    const_zeros_b = torch.zeros((world_model.state_dim,), device=wm_device, dtype=wm_dtype)
    const_zeros_prior = torch.zeros((horizon, world_model.action_dim), device=wm_device, dtype=wm_dtype)

    buf_scale = buf_scalars[0]
    buf_pw = buf_scalars[1]
    buf_beta = buf_scalars[2]
    buf_lam_v = buf_scalars[3]
    buf_mppi_temp = buf_scalars[4]
    buf_min_std = buf_scalars[5]
    buf_max_std = buf_scalars[6]

    def _body() -> None:
        actions = torch.clamp(buf_mean.unsqueeze(0) + buf_std.unsqueeze(0) * buf_noise, -buf_scale, buf_scale)
        cur_s_k = buf_s.view(1, 1, -1).expand(k, samples, -1)
        factor = 1.0
        head_returns: Tensor | None = None
        for step in range(horizon):
            act_t = actions[:, step, :]
            act_k = act_t.unsqueeze(0).expand(k, -1, -1)
            z_k = world_model.encode(cur_s_k, detach=True)
            step_r = world_model.predict_rewards_k(z_k, act_k)
            head_returns = step_r if step == 0 else (head_returns + factor * step_r)  # type: ignore[operator]
            deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
            cur_s_k = cur_s_k + (buf_g * deltas_k + buf_b)
            factor *= gamma_f
        assert head_returns is not None
        final_z_k = world_model.encode(cur_s_k, detach=True)
        desc_k = buf_desc.view(1, 1, -1).expand(k, samples, -1)
        head_returns = head_returns + (factor * buf_lam_v) * world_model.predict_values_k(final_z_k, desc_k)
        mean_ret = head_returns.mean(dim=0)
        spread = head_returns.std(dim=0, unbiased=False)
        prior_pen = buf_pw * ((actions - buf_prior.unsqueeze(0)) ** 2).sum(dim=(1, 2))
        scores = mean_ret - buf_beta * spread - prior_pen
        safe_scores = torch.where(torch.isfinite(scores), scores, const_neg_inf)
        temp = buf_mppi_temp * torch.maximum(safe_scores.std(unbiased=False), const_one)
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
    use_affine_graph = (
        anchor is not None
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
        cur_s_k = s.view(1, 1, -1).expand(k, samples, -1)
        head_returns: Tensor | None = None
        factor = 1.0
        for step in range(horizon):
            act_t = actions_aligned[:, step, :]
            act_k = act_t.unsqueeze(0).expand(k, -1, -1)
            # Encode each head's own diverging state trajectory so MPPI cannot exploit mean collapse.
            z_k = world_model.encode(cur_s_k, detach=True)
            step_r = world_model.predict_rewards_k(z_k, act_k)
            head_returns = step_r if step == 0 else (head_returns + factor * step_r)  # type: ignore[operator]
            deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
            if adapted and residual_adapter is not None:
                cur_s_k = cur_s_k + residual_adapter.apply_dynamics_correction(deltas_k, cur_s_k, act_k)
            else:
                cur_s_k = cur_s_k + deltas_k
            factor *= config.gamma
        assert head_returns is not None
        final_z_k = world_model.encode(cur_s_k, detach=True)
        desc_k = desc_aligned.unsqueeze(0).expand(k, -1, -1)
        head_returns = head_returns + (factor * lambda_v) * world_model.predict_values_k(final_z_k, desc_k)
        mean_ret = head_returns.mean(dim=0)
        spread = head_returns.std(dim=0, unbiased=False)
        scores = mean_ret - beta * spread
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
    if action_prior is not None and pw > 0.0:
        if action_prior.shape != (horizon, act_dim):
            raise ValueError(
                f"action_prior must have shape [{horizon}, {act_dim}]; got {tuple(action_prior.shape)}."
            )
        prior_aligned = action_prior.detach().to(device=device, dtype=dtype)

    use_step_graph = (
        anchor is not None
        and _can_use_cuda_graph(device, dtype, world_model, anchor)
        and (
            not adapted
            or (
                residual_adapter is not None
                and residual_adapter._affine_gain is not None
                and residual_adapter._affine_bias is not None
            )
        )
    )
    if use_step_graph:
        beta = config.mppi_beta_uncertainty if beta_uncertainty is None else float(beta_uncertainty)
        lambda_v = 1.0
        if adapted and residual_adapter is not None:
            delta_std = anchor.delta_std if anchor is not None else None
            norm_drift = residual_adapter.normalized_drift(delta_std=delta_std)
            lambda_v = max(float(config.mppi_value_discount_under_shift), 1.0 / (1.0 + norm_drift))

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
            const_ones_g,
            const_zeros_b,
            const_zeros_prior,
            _keep_neg_inf,
            _keep_one,
        ) = _get_mppi_step_graph_runner(world_model, samples, horizon, float(config.gamma), device, dtype)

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
        if adapted and residual_adapter is not None and residual_adapter._affine_gain is not None and residual_adapter._affine_bias is not None:
            buf_g.copy_(residual_adapter._affine_gain)
            buf_b.copy_(residual_adapter._affine_bias)
        else:
            buf_g.copy_(const_ones_g)
            buf_b.copy_(const_zeros_b)
        buf_scalars.copy_(
            torch.tensor(
                [scale, eff_pw, beta, lambda_v, float(config.mppi_temperature), min_std, max_std],
                dtype=dtype,
            )
        )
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
        scores = score_mppi_batch(
            world_model=world_model,
            state=s,
            actions=actions,
            desc_batch=desc_batch,
            config=config,
            residual_adapter=residual_adapter,
            adapted=adapted,
            beta_uncertainty=beta_uncertainty,
            action_prior=action_prior,
            action_prior_weight=action_prior_weight,
        )
        safe_scores = torch.where(
            torch.isfinite(scores),
            scores,
            torch.full_like(scores, -1e9),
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
    )
    return action, adapted


@torch.no_grad()
def _compute_window_td_details(
    world_model: ValueEnsemble,
    calibrator: MondrianEnsembleCalibrator,
    window: Sequence[tuple[Tensor, Tensor, float]],
    descriptor: Tensor,
    current_state: Tensor,
    config: AgentConfig,
    uncertainty_source: str,
) -> tuple[float, float, float, float] | None:
    """Return (td_residual, threshold, pred_return, raw_spread) once online_window steps are buffered."""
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

    g_obs = 0.0
    discount = 1.0
    for _, _, reward in window:
        g_obs += discount * reward
        discount *= config.gamma

    gamma_f = float(config.gamma)
    has_anchor = world_model.state_delta_anchor is not None
    if _can_use_cuda_graph(wm_device, wm_dtype, world_model, world_model.state_delta_anchor):
        cache = _get_wm_graph_cache(world_model)
        key = ("td_nom", _module_graph_version(world_model), w, gamma_f, has_anchor, wm_device, wm_dtype)
        runner = cache.get(key)
        if runner is None:
            buf_start_s = torch.zeros((1, world_model.state_dim), device=wm_device, dtype=wm_dtype)
            buf_actions = torch.zeros((1, w, world_model.action_dim), device=wm_device, dtype=wm_dtype)
            buf_cur_s = torch.zeros((1, world_model.state_dim), device=wm_device, dtype=wm_dtype)
            buf_desc = torch.zeros((1, world_model.desc_dim), device=wm_device, dtype=wm_dtype)
            buf_out = torch.zeros((4,), device=wm_device, dtype=wm_dtype)

            def _body() -> None:
                stats_g = world_model.rollout_return_stats(buf_start_s, buf_actions, buf_desc, gamma=gamma_f)
                v_now_g = world_model.mean_value(buf_cur_s, buf_desc).reshape(())
                buf_out[0].copy_(v_now_g)
                buf_out[1].copy_(stats_g.mean_return.reshape(()))
                buf_out[2].copy_(stats_g.value_spread.reshape(()))
                if stats_g.state_delta_spread is not None:
                    buf_out[3].copy_(stats_g.state_delta_spread.reshape(()))

            graph = _capture_cuda_graph(wm_device, _body)
            runner = (graph, buf_start_s, buf_actions, buf_cur_s, buf_desc, buf_out)
            cache[key] = runner

        graph, buf_start_s, buf_actions, buf_cur_s, buf_desc, buf_out = runner
        buf_start_s.copy_(start_state)
        buf_actions.copy_(actions)
        buf_cur_s[0].copy_(cur_s)
        buf_desc.copy_(desc)
        graph.replay()
        v_now, pred_return, val_f, dyn_f = buf_out.cpu().tolist()
        td_residual = abs(pred_return - (g_obs + discount * v_now))
        val_np = np.array([val_f], dtype=np.float32)
        dyn_np = np.array([dyn_f], dtype=np.float32) if has_anchor else None
        raw_spread = calibrator.combine_spreads(w, val_np, dyn_np, uncertainty_source)
        threshold = float(calibrator.scale(w, np.array([pred_return]), raw_spread)[0])
        return td_residual, threshold, pred_return, float(raw_spread[0])

    stats = world_model.rollout_return_stats(start_state, actions, desc, gamma=gamma_f)
    v_now_t = world_model.mean_value(cur_s.unsqueeze(0), desc).reshape(())
    if stats.state_delta_spread is not None:
        packed = torch.stack(
            [v_now_t, stats.mean_return.reshape(()), stats.value_spread.reshape(()), stats.state_delta_spread.reshape(())]
        ).cpu().tolist()
        v_now, pred_return, val_f, dyn_f = packed
        val_np = np.array([val_f], dtype=np.float32)
        dyn_np = np.array([dyn_f], dtype=np.float32)
    else:
        packed = torch.stack([v_now_t, stats.mean_return.reshape(()), stats.value_spread.reshape(())]).cpu().tolist()
        v_now, pred_return, val_f = packed
        val_np = np.array([val_f], dtype=np.float32)
        dyn_np = None

    td_residual = abs(pred_return - (g_obs + discount * v_now))
    raw_spread = calibrator.combine_spreads(w, val_np, dyn_np, uncertainty_source)
    threshold = float(calibrator.scale(w, np.array([pred_return]), raw_spread)[0])
    return td_residual, threshold, pred_return, float(raw_spread[0])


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
    details = _compute_window_td_details(
        world_model=world_model,
        calibrator=calibrator,
        window=window,
        descriptor=descriptor,
        current_state=current_state,
        config=config,
        uncertainty_source=uncertainty_source,
    )
    if details is None:
        return None
    td_residual, threshold, _, _ = details
    return td_residual, threshold


def _compute_ucb_scores_vector(
    q_arr: NDArray[np.float64],
    u_arr: NDArray[np.float64],
    discounted_counts: NDArray[np.float64],
    step: int,
    config: AgentConfig,
) -> NDArray[np.float64]:
    log_term = math.log(step + 2.0)
    penalty = np.where(np.isnan(u_arr), np.nan, 0.0) if config.ucb_beta_val == 0.0 else config.ucb_beta_val * u_arr
    ucb_scores = q_arr - penalty + config.ucb_kappa * np.sqrt(log_term / (discounted_counts + 1.0))
    return np.where(np.isnan(ucb_scores), -np.inf, ucb_scores)


def _select_ucb_index_with_scores(
    q_values: NDArray[np.floating],
    uncertainty: NDArray[np.floating],
    ucb_counts: NDArray[np.float64],
    step: int,
    config: AgentConfig,
    tau_oos: float | None = None,
    exclude_niche: int | None = None,
    *,
    update_counts: bool = True,
) -> tuple[int, float, NDArray[np.float64]]:
    q_arr = np.asarray(q_values, dtype=np.float64)
    u_arr = np.asarray(uncertainty, dtype=np.float64)
    if exclude_niche is not None and not (0 <= exclude_niche < u_arr.size):
        raise ValueError(f"exclude_niche {exclude_niche} out of range [0, {u_arr.size}).")
    effective_counts = ucb_counts * config.ucb_discount
    raw_scores = _compute_ucb_scores_vector(q_arr, u_arr, effective_counts, step, config)
    valid_mask = np.ones(u_arr.size, dtype=bool)
    if exclude_niche is not None and u_arr.size > 1:
        valid_mask[exclude_niche] = False
        safe_scores = np.where(valid_mask, raw_scores, -np.inf)
    else:
        safe_scores = raw_scores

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
    if update_counts:
        ucb_counts *= config.ucb_discount
        ucb_counts[best_idx] += 1.0
    return best_idx, float(np.min(u_arr[valid_mask])), raw_scores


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
    best_idx, min_u, _ = _select_ucb_index_with_scores(
        q_values,
        uncertainty,
        ucb_counts,
        step,
        config,
        tau_oos=tau_oos,
        exclude_niche=exclude_niche,
    )
    return best_idx, min_u


class ShiftDetector:
    """Online conformal TD + betting CUSUM + dynamics-RMSE shift detector state."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.window: deque[tuple[Tensor, Tensor, float]] = deque(maxlen=config.online_window)
        self.dyn_rmse_window: deque[float] = deque(maxlen=config.online_window)
        self.steps_since_check: int = 0
        self.violation_streak: int = 0
        self.in_alert: bool = False
        self.post_switch_clean_windows: int = 0
        self.adapted_clean_windows: int = 0
        self.cusum_score: float = 0.0
        self.fast_surprise_streak: int = 0
        self.tier3_stabilize_used: bool = False

    def reset(self) -> None:
        self.window.clear()
        self.dyn_rmse_window.clear()
        self.steps_since_check = 0
        self.violation_streak = 0
        self.in_alert = False
        self.post_switch_clean_windows = 0
        self.adapted_clean_windows = 0
        self.cusum_score = 0.0
        self.fast_surprise_streak = 0
        self.tier3_stabilize_used = False

    def clear_on_switch(self) -> None:
        """Reset transient monitoring buffers after an accepted Tier-2 switch or rollback."""
        self.window.clear()
        self.dyn_rmse_window.clear()
        self.steps_since_check = 0
        self.violation_streak = 0
        self.in_alert = False
        self.post_switch_clean_windows = 0
        self.adapted_clean_windows = 0
        self.cusum_score = 0.0
        self.fast_surprise_streak = 0
        self.tier3_stabilize_used = False

    def record_step(self, s: Tensor, a: Tensor, reward: float) -> None:
        self.window.append((s, a, reward))
        self.steps_since_check += 1

    def record_step_rmse(self, step_rmse: float, step_thr: float | None) -> None:
        self.dyn_rmse_window.append(step_rmse)
        if step_thr is not None and step_rmse > step_thr:
            self.fast_surprise_streak += 1
        else:
            self.fast_surprise_streak = 0

    def is_fast_surprise(self, step: int, on_nominal: bool) -> bool:
        if self.config.detector_mode == "conformal_only":
            return False
        return (
            self.fast_surprise_streak >= 2
            and step >= self.config.residual_min_steps
            and not self.in_alert
            and on_nominal
        )

    def update_cusum(self, p_val: float | None) -> None:
        if self.config.detector_mode == "rmse_only":
            return
        if p_val is not None and math.isfinite(p_val):
            kappa = self.config.conformal_cusum_kappa
            drift = self.config.conformal_cusum_drift
            log_e = math.log(kappa * (max(float(p_val), 0.005) ** (kappa - 1.0)))
            self.cusum_score = float(
                min(max(self.cusum_score + log_e - drift, 0.0), self.config.conformal_cusum_max)
            )

    def evaluate_window_alarm(
        self,
        *,
        on_nominal: bool,
        td_res: float,
        thresh: float,
        mean_dyn_rmse: float | None,
        stratum_dyn_thr: float | None,
        stratum_dyn_q50: float | None,
        stratum_dyn_q80: float | None,
        step_dyn_thr: float | None,
        fast_surprise: bool,
    ) -> tuple[bool, bool, bool, bool]:
        """Return (confirmed_violation, single_violation, cusum_alert, severe_dyn_violation)."""
        mode = self.config.detector_mode
        window_max_dyn = max(self.dyn_rmse_window) if self.dyn_rmse_window else None
        severe_dyn_violation = bool(
            mode != "conformal_only"
            and on_nominal
            and (
                (stratum_dyn_thr is not None and mean_dyn_rmse is not None and mean_dyn_rmse > stratum_dyn_thr)
                or (step_dyn_thr is not None and window_max_dyn is not None and window_max_dyn > step_dyn_thr)
            )
        )
        if mode == "rmse_only":
            single_violation = severe_dyn_violation
            cusum_alert = False
        elif mode == "conformal_only":
            single_violation = td_res > thresh
            cusum_alert = self.cusum_score >= self.config.conformal_cusum_threshold
        elif on_nominal and stratum_dyn_q50 is not None and mean_dyn_rmse is not None:
            assert stratum_dyn_q80 is not None
            extreme_td_violation = td_res > 2.5 * thresh
            single_violation = (
                ((td_res > thresh) and (mean_dyn_rmse > stratum_dyn_q50))
                or extreme_td_violation
                or severe_dyn_violation
            )
            cusum_alert = (self.cusum_score >= self.config.conformal_cusum_threshold) and (
                mean_dyn_rmse > stratum_dyn_q80 or extreme_td_violation
            )
        else:
            single_violation = td_res > thresh
            cusum_alert = self.cusum_score >= self.config.conformal_cusum_threshold

        if self.in_alert:
            if (not single_violation) and (self.cusum_score < self.config.conformal_cusum_threshold):
                self.in_alert = False
                self.violation_streak = 0
                self.cusum_score = 0.0
                confirmed_violation = False
            else:
                confirmed_violation = True
        else:
            if single_violation:
                self.violation_streak += 1
                self.post_switch_clean_windows = 0
                self.adapted_clean_windows = 0
            else:
                self.violation_streak = 0
            if cusum_alert or fast_surprise or severe_dyn_violation:
                self.post_switch_clean_windows = 0
                self.adapted_clean_windows = 0
            confirmed_violation = (
                fast_surprise
                or severe_dyn_violation
                or cusum_alert
                or (self.violation_streak >= self.config.confirm_windows)
            )
        return confirmed_violation, single_violation, cusum_alert, severe_dyn_violation


class Tier2Selector:
    """Discounted-UCB backup selector, dominance margin check, and nominal rollback/probing."""

    def __init__(self, num_niches: int, config: AgentConfig) -> None:
        self.config = config
        self.ucb_counts = np.zeros(num_niches, dtype=np.float64)

    def reset(self) -> None:
        self.ucb_counts.fill(0.0)

    def commit_switch(self, niche_idx: int) -> None:
        self.ucb_counts *= self.config.ucb_discount
        self.ucb_counts[niche_idx] += 1.0

    def score_all(
        self, q_np: NDArray[np.floating], u_cal: NDArray[np.floating], step: int
    ) -> NDArray[np.float64]:
        disc_counts = self.ucb_counts * self.config.ucb_discount
        return _compute_ucb_scores_vector(q_np, u_cal, disc_counts, step, self.config)

    def select_backup(
        self,
        q_np: NDArray[np.floating],
        u_cal: NDArray[np.floating],
        *,
        step: int,
        active_niche: int,
        tau_oos: float | None = None,
        exclude_niche: int | None = None,
        update_counts: bool = False,
    ) -> tuple[int, float, float, float, float]:
        """Return (best_idx, min_u_cal, best_ucb, current_ucb, best_u_cal)."""
        best_idx, min_u_cal, safe_scores = _select_ucb_index_with_scores(
            q_np,
            u_cal,
            self.ucb_counts,
            step,
            self.config,
            tau_oos=tau_oos,
            exclude_niche=exclude_niche,
            update_counts=update_counts,
        )
        return (
            best_idx,
            min_u_cal,
            float(safe_scores[best_idx]),
            float(safe_scores[active_niche]),
            float(u_cal[best_idx]),
        )

    def should_switch(
        self,
        *,
        best_alt_idx: int,
        active_niche: int,
        nominal_niche: int,
        min_u_cal: float,
        best_u_cal: float,
        tau_oos: float,
        best_alt_ucb: float,
        current_ucb: float,
    ) -> bool:
        """Enforce support bound and optional uncertainty-scaled dominance margin before switching."""
        if best_alt_idx == active_niche or min_u_cal > tau_oos:
            return False
        if self.config.switch_margin is None:
            return True
        margin = float(self.config.switch_margin)
        if active_niche == nominal_niche and self.config.switch_margin_uncertainty_scale > 0.0:
            margin += self.config.switch_margin_uncertainty_scale * max(float(best_u_cal), 0.0)
        return best_alt_ucb >= current_ucb + margin

    def score_pair(
        self,
        q_nom: float,
        q_act: float,
        u_nom: float,
        u_act: float,
        *,
        step: int,
        nominal_niche: int,
        active_niche: int,
    ) -> tuple[float, float]:
        q_pair = np.array([q_nom, q_act], dtype=np.float64)
        u_pair = np.array([u_nom, u_act], dtype=np.float64)
        cnt_pair = np.array(
            [self.ucb_counts[nominal_niche], self.ucb_counts[active_niche]], dtype=np.float64
        ) * self.config.ucb_discount
        scores = _compute_ucb_scores_vector(q_pair, u_pair, cnt_pair, step, self.config)
        return float(scores[0]), float(scores[1])

    def nominal_beats_active_pair(
        self,
        q_nom: float,
        q_act: float,
        u_nom: float,
        u_act: float,
        *,
        step: int,
        nominal_niche: int,
        active_niche: int,
        tau_oos: float,
        margin: float | None = None,
    ) -> bool:
        """Check whether nominal_niche is in support and beats active_niche using 2-niche scores."""
        if not (math.isfinite(u_nom) and u_nom <= tau_oos):
            return False
        nom_score, cur_score = self.score_pair(
            q_nom, q_act, u_nom, u_act, step=step, nominal_niche=nominal_niche, active_niche=active_niche
        )
        if margin is not None:
            return nom_score >= cur_score + margin if margin > 0.0 else nom_score > cur_score
        if self.config.switch_margin is not None and self.config.switch_margin > 0.0:
            return nom_score >= cur_score + self.config.switch_margin
        return nom_score > cur_score

    def nominal_beats_active(
        self,
        q_np: NDArray[np.floating],
        u_cal: NDArray[np.floating],
        *,
        step: int,
        nominal_niche: int,
        active_niche: int,
        tau_oos: float,
        margin: float | None = None,
    ) -> bool:
        """Check whether nominal_niche is in support and beats active_niche by margin."""
        if not (np.isfinite(u_cal[nominal_niche]) and float(u_cal[nominal_niche]) <= tau_oos):
            return False
        safe_scores = self.score_all(q_np, u_cal, step)
        nom_score = float(safe_scores[nominal_niche])
        cur_score = float(safe_scores[active_niche])
        if margin is not None:
            return nom_score >= cur_score + margin if margin > 0.0 else nom_score > cur_score
        if self.config.switch_margin is not None and self.config.switch_margin > 0.0:
            return nom_score >= cur_score + self.config.switch_margin
        return nom_score > cur_score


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
        nominal_policy: nn.Module | None = None,
        adapted_niche_value_weight: float = 0.0,
        residual_adapter: ResidualDynamicsAdapter | None = None,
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
        if uncertainty_source not in {"value", "state_delta", "max", "rms"}:
            raise ValueError("uncertainty_source must be 'value', 'state_delta', 'max', or 'rms'.")
        if uncertainty_source in {"state_delta", "max", "rms"} and world_model.state_delta_anchor is None:
            raise ValueError(
                f"uncertainty_source={uncertainty_source!r} requires world_model.state_delta_anchor to be enabled."
            )

        if isinstance(adapted_niche_value_weight, bool) or not isinstance(
            adapted_niche_value_weight, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"adapted_niche_value_weight must be a finite float >= 0; got {adapted_niche_value_weight!r}."
            )
        eta = float(adapted_niche_value_weight)
        if not math.isfinite(eta) or eta < 0.0:
            raise ValueError(
                f"adapted_niche_value_weight must be a finite float >= 0; got {adapted_niche_value_weight!r}."
            )

        self.actor = actor
        self.world_model = world_model
        self.calibrator = calibrator
        self.archive_descriptors = archive_descriptors.detach()
        self.config = config or AgentConfig()
        self.uncertainty_source = uncertainty_source
        self.nominal_niche = int(nominal_niche)
        self.use_base_on_nominal = bool(use_base_on_nominal)
        self.nominal_policy = nominal_policy
        self.adapted_niche_value_weight: float = eta

        self._allow_niche_switch = bool(self.config.allow_niche_switch)
        self._use_residual_adapter = bool(self.config.use_residual_adapter)

        if residual_adapter is not None:
            if (
                residual_adapter.state_dim != world_model.state_dim
                or residual_adapter.action_dim != world_model.action_dim
            ):
                raise ValueError(
                    f"residual_adapter dims ({residual_adapter.state_dim}, {residual_adapter.action_dim}) != "
                    f"world_model dims ({world_model.state_dim}, {world_model.action_dim})."
                )
            self.residual_adapter = residual_adapter
        else:
            self.residual_adapter = ResidualDynamicsAdapter(
                state_dim=world_model.state_dim,
                action_dim=world_model.action_dim,
                buffer_size=self.config.residual_buffer_size,
                min_steps=self.config.residual_min_steps,
                ridge_lambda=self.config.ridge_lambda,
                delta_std=(
                    world_model.state_delta_anchor.delta_std
                    if world_model.state_delta_anchor is not None
                    else None
                ),
            )
        self.shift_detector = ShiftDetector(self.config)
        self.tier2_selector = Tier2Selector(archive_descriptors.shape[0], self.config)
        self._active_niche = self.nominal_niche
        self._step = 0
        self._switched_from_nominal = False
        self._prev_mppi_mean: Tensor | None = None
        self._s2_queue: deque[Tensor] = deque()
        self._last_s2_adapted: bool = False
        self._last_alert_td: float | None = None
        self._last_alert_thresh: float | None = None
        self._last_s2_warm_niche: int = self.nominal_niche
        self._descs_wm_cache: Tensor | None = None
        self._s1_nom_graph: tuple[Any, ...] | None = None
        self._s1_actor_graph: tuple[Any, ...] | None = None
        self._niche_eval_graphs: dict[Any, Any] = {}

    # Backward-compatible state properties delegating to ShiftDetector and Tier2Selector.
    @property
    def _window(self) -> deque[tuple[Tensor, Tensor, float]]:
        return self.shift_detector.window

    @property
    def _dyn_rmse_window(self) -> deque[float]:
        return self.shift_detector.dyn_rmse_window

    @property
    def _ucb_counts(self) -> NDArray[np.float64]:
        return self.tier2_selector.ucb_counts

    @_ucb_counts.setter
    def _ucb_counts(self, value: NDArray[np.float64]) -> None:
        self.tier2_selector.ucb_counts = value

    @property
    def _steps_since_check(self) -> int:
        return self.shift_detector.steps_since_check

    @_steps_since_check.setter
    def _steps_since_check(self, value: int) -> None:
        self.shift_detector.steps_since_check = value

    @property
    def _violation_streak(self) -> int:
        return self.shift_detector.violation_streak

    @_violation_streak.setter
    def _violation_streak(self, value: int) -> None:
        self.shift_detector.violation_streak = value

    @property
    def _in_alert(self) -> bool:
        return self.shift_detector.in_alert

    @_in_alert.setter
    def _in_alert(self, value: bool) -> None:
        self.shift_detector.in_alert = value

    @property
    def _post_switch_clean_windows(self) -> int:
        return self.shift_detector.post_switch_clean_windows

    @_post_switch_clean_windows.setter
    def _post_switch_clean_windows(self, value: int) -> None:
        self.shift_detector.post_switch_clean_windows = value

    @property
    def _cusum_score(self) -> float:
        return self.shift_detector.cusum_score

    @_cusum_score.setter
    def _cusum_score(self, value: float) -> None:
        self.shift_detector.cusum_score = value

    @property
    def _fast_surprise_streak(self) -> int:
        return self.shift_detector.fast_surprise_streak

    @_fast_surprise_streak.setter
    def _fast_surprise_streak(self, value: int) -> None:
        self.shift_detector.fast_surprise_streak = value

    def _archive_descs_for(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        if (
            self._descs_wm_cache is None
            or self._descs_wm_cache.device != device
            or self._descs_wm_cache.dtype != dtype
        ):
            self._descs_wm_cache = self.archive_descriptors.to(device=device, dtype=dtype)
        return self._descs_wm_cache

    def _nominal_policy_module(self) -> nn.Module | None:
        return self.nominal_policy if self.nominal_policy is not None else self.actor.base_policy

    def reset_episode(self, initial_niche: int | None = None) -> None:
        niche = self.nominal_niche if initial_niche is None else int(initial_niche)
        if not 0 <= niche < self.archive_descriptors.shape[0]:
            raise ValueError(
                f"initial_niche {niche} out of range [0, {self.archive_descriptors.shape[0]})."
            )
        self.shift_detector.reset()
        self.residual_adapter.reset()
        self.tier2_selector.reset()
        self._active_niche = niche
        self._step = 0
        self._switched_from_nominal = False
        self._prev_mppi_mean = None
        self._s2_queue.clear()
        self._last_s2_adapted = False
        self._last_alert_td = None
        self._last_alert_thresh = None
        self._last_s2_warm_niche = niche

    def observe_transition(self, state: Tensor, action: Tensor, reward: float, next_state: Tensor) -> None:
        """Record one executed real transition into the TD window and ridge residual buffer."""
        reward_f = float(reward)
        if not math.isfinite(reward_f):
            raise ValueError(f"reward must be finite; got {reward}.")
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        anchor = self.world_model.state_delta_anchor
        # Fuse input finiteness checks into _observe_dyn_step_fast's single CUDA-graph sync when anchor is present.
        req_fin = anchor is None
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype, require_finite=req_fin)
        a = _align_flat_tensor(action, self.world_model.action_dim, "action", wm_device, wm_dtype, require_finite=req_fin)
        ns = _align_flat_tensor(
            next_state, self.world_model.state_dim, "next_state", wm_device, wm_dtype, require_finite=req_fin
        )
        residual, nom_delta, step_rmse, finite_ok = _observe_dyn_step_fast(self.world_model, s, a, ns)
        if not finite_ok:
            raise ValueError("Non-finite state, action, next_state, residual, or nominal delta in observe_transition.")
        self.shift_detector.record_step(s, a, reward_f)

        self.residual_adapter.add(
            s,
            a,
            residual,
            nom_delta=nom_delta if anchor is not None else None,
            raw_reward=reward_f if self._use_residual_adapter else None,
            world_model=self.world_model if self._use_residual_adapter else None,
            _skip_finite_check=True,
        )
        if anchor is not None and step_rmse is not None:
            w = self.config.online_window
            step_thr = (
                self.calibrator.get_table(w).step_dyn_rmse_threshold
                if w in self.calibrator.horizons
                else None
            )
            self.shift_detector.record_step_rmse(step_rmse, step_thr)

    def _select_raw_spread(self, value_spread: Tensor, state_delta_spread: Tensor | None) -> np.ndarray:
        val_np = value_spread.detach().cpu().numpy()
        dyn_np = None if state_delta_spread is None else state_delta_spread.detach().cpu().numpy()
        return self.calibrator.combine_spreads(
            self.config.online_window, val_np, dyn_np, self.uncertainty_source
        )

    def _call_actor(self, z: Tensor, desc: Tensor, state: Tensor | None = None) -> Tensor:
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        a_device, a_dtype = _module_device_dtype(self.actor)
        if a_device is not None and a_dtype is not None and (z.device != a_device or z.dtype != a_dtype):
            z_in = z.to(device=a_device, dtype=a_dtype)
            d_in = desc.to(device=a_device, dtype=a_dtype)
            s_in = None if state is None else state.to(device=a_device, dtype=a_dtype)
            act = self.actor(z_in, d_in, state=s_in) if s_in is not None else self.actor(z_in, d_in)
        else:
            act = self.actor(z, desc, state=state) if state is not None else self.actor(z, desc)
        return act if (act.device == wm_device and act.dtype == wm_dtype) else act.to(device=wm_device, dtype=wm_dtype)

    def _call_base_policy(self, z: Tensor, state: Tensor | None = None) -> Tensor:
        base_mod = self._nominal_policy_module()
        if base_mod is None:
            raise RuntimeError("nominal_policy and actor.base_policy are both None; cannot compute base policy action.")
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        bp_dev, bp_dt = _module_device_dtype(base_mod)
        use_raw = state is not None and getattr(base_mod, "uses_raw_state", False)
        with torch.no_grad():
            if bp_dev is not None and bp_dt is not None:
                if use_raw:
                    assert state is not None
                    s_in = state if (state.device == bp_dev and state.dtype == bp_dt) else state.to(device=bp_dev, dtype=bp_dt)
                    z_in = z if (z.device == bp_dev and z.dtype == bp_dt) else z.to(device=bp_dev, dtype=bp_dt)
                    act = base_mod(z_in, state=s_in)
                else:
                    z_in = z if (z.device == bp_dev and z.dtype == bp_dt) else z.to(device=bp_dev, dtype=bp_dt)
                    act = base_mod(z_in)
            else:
                act = base_mod(z, state=state) if use_raw else base_mod(z)
        act = torch.clamp(act, -self.actor.action_scale, self.actor.action_scale)
        return act if (act.device == wm_device and act.dtype == wm_dtype) else act.to(device=wm_device, dtype=wm_dtype)

    def _system1_action(self, state: Tensor, niche_idx: int) -> Tensor:
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype)
        base_mod = self._nominal_policy_module()
        use_nom_base = self.use_base_on_nominal and base_mod is not None and niche_idx == self.nominal_niche

        if use_nom_base:
            assert base_mod is not None
            uses_raw = bool(getattr(base_mod, "uses_raw_state", False))
            if _can_use_cuda_graph(wm_device, wm_dtype, self.world_model if not uses_raw else None, base_mod):
                key = (
                    _module_graph_version(self.world_model) if not uses_raw else 0,
                    _module_graph_version(base_mod),
                    uses_raw,
                    wm_device,
                    wm_dtype,
                )
                if self._s1_nom_graph is None or self._s1_nom_graph[0] != key:
                    buf_s = torch.zeros((1, self.world_model.state_dim), device=wm_device, dtype=wm_dtype)
                    buf_act = torch.zeros((self.world_model.action_dim,), device=wm_device, dtype=wm_dtype)
                    scale = self.actor.action_scale

                    def _body() -> None:
                        if uses_raw:
                            act_g = torch.clamp(base_mod(buf_s, state=buf_s), -scale, scale)
                        else:
                            z_g = self.world_model.encode(buf_s, detach=True)
                            act_g = torch.clamp(base_mod(z_g), -scale, scale)
                        buf_act.copy_(act_g.squeeze(0))

                    graph = _capture_cuda_graph(wm_device, _body)
                    self._s1_nom_graph = (key, graph, buf_s, buf_act)
                _, graph, buf_s, buf_act = self._s1_nom_graph
                buf_s[0].copy_(s)
                graph.replay()
                return buf_act.clone()
            s_in = s.unsqueeze(0)
            if uses_raw:
                return self._call_base_policy(s_in, state=s_in).squeeze(0)
            z = self.world_model.encode(s_in, detach=True)
            return self._call_base_policy(z, state=s_in).squeeze(0)

        descs_wm = self._archive_descs_for(wm_device, wm_dtype)
        desc = descs_wm[niche_idx]
        if _can_use_cuda_graph(wm_device, wm_dtype, self.world_model, self.actor, getattr(self.actor, "base_policy", None)):
            key = (
                _module_graph_version(self.world_model),
                _module_graph_version(self.actor),
                _module_graph_version(getattr(self.actor, "base_policy", None)),
                wm_device,
                wm_dtype,
            )
            if self._s1_actor_graph is None or self._s1_actor_graph[0] != key:
                buf_s = torch.zeros((1, self.world_model.state_dim), device=wm_device, dtype=wm_dtype)
                buf_desc = torch.zeros((1, self.world_model.desc_dim), device=wm_device, dtype=wm_dtype)
                buf_act = torch.zeros((self.world_model.action_dim,), device=wm_device, dtype=wm_dtype)

                def _body() -> None:
                    z_g = self.world_model.encode(buf_s, detach=True)
                    buf_act.copy_(self.actor(z_g, buf_desc, state=buf_s).squeeze(0))

                graph = _capture_cuda_graph(wm_device, _body)
                self._s1_actor_graph = (key, graph, buf_s, buf_desc, buf_act)
            _, graph, buf_s, buf_desc, buf_act = self._s1_actor_graph
            buf_s[0].copy_(s)
            buf_desc[0].copy_(desc)
            graph.replay()
            return buf_act.clone()

        s_in = s.unsqueeze(0)
        z = self.world_model.encode(s_in, detach=True)
        return self._call_actor(z, desc.unsqueeze(0), state=s_in).squeeze(0)

    @torch.no_grad()
    def _compute_adapted_window_td_details(
        self, current_state: Tensor
    ) -> tuple[float, float, float, float, float, float | None] | None:
        """Compute w-step TD residual using the residual-adapted world model for switched backup niches."""
        anchor = self.world_model.state_delta_anchor
        w = self.config.online_window
        if (
            anchor is None
            or len(self._window) < w
            or not (self._use_residual_adapter and self.residual_adapter.is_ready and self.residual_adapter.fit())
        ):
            return None
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        cur_s = _align_flat_tensor(
            current_state, self.world_model.state_dim, "current_state", wm_device, wm_dtype
        )
        descs_wm = self._archive_descs_for(wm_device, wm_dtype)
        desc = descs_wm[self._active_niche].reshape(1, -1)
        k = self.world_model.config.ensemble_size
        obs_std = anchor.obs_std.to(device=wm_device, dtype=wm_dtype)
        reward_offset = self.residual_adapter.predict_reward_offset() if self.config.mppi_reward_adapt else 0.0
        start_s = _align_flat_tensor(self._window[0][0], self.world_model.state_dim, "window[0][0]", wm_device, wm_dtype)
        gamma_f = float(self.config.gamma)

        g_obs = 0.0
        factor_obs = 1.0
        win_actions: list[Tensor] = []
        for _, raw_act, rew in self._window:
            win_actions.append(_align_flat_tensor(raw_act, self.world_model.action_dim, "window_action", wm_device, wm_dtype))
            g_obs += factor_obs * rew
            factor_obs *= gamma_f
        actions_t = torch.stack(win_actions, dim=0)

        use_graph = (
            _can_use_cuda_graph(wm_device, wm_dtype, self.world_model, anchor)
            and self.residual_adapter._affine_gain is not None
            and self.residual_adapter._affine_bias is not None
        )
        if use_graph:
            cache = _get_wm_graph_cache(self.world_model)
            key = ("td_adp", _module_graph_version(self.world_model), w, gamma_f, wm_device, wm_dtype)
            runner = cache.get(key)
            if runner is None:
                buf_start_s = torch.zeros((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                buf_actions = torch.zeros((w, self.world_model.action_dim), device=wm_device, dtype=wm_dtype)
                buf_cur_s = torch.zeros((1, self.world_model.state_dim), device=wm_device, dtype=wm_dtype)
                buf_desc = torch.zeros((1, self.world_model.desc_dim), device=wm_device, dtype=wm_dtype)
                buf_g = torch.ones((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                buf_b = torch.zeros((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                buf_rew_off = torch.zeros((), device=wm_device, dtype=wm_dtype)
                buf_out = torch.zeros((4,), device=wm_device, dtype=wm_dtype)

                def _body() -> None:
                    cur_s_k = buf_start_s.view(1, 1, -1).expand(k, 1, -1)
                    head_ret: Tensor | None = None
                    spreads_g: list[Tensor] = []
                    fac = 1.0
                    for step_i in range(w):
                        act_k = buf_actions[step_i].view(1, 1, -1).expand(k, 1, -1)
                        z_k = self.world_model.encode(cur_s_k, detach=True)
                        step_r = self.world_model.predict_rewards_k(z_k, act_k) + buf_rew_off
                        head_ret = step_r if step_i == 0 else (head_ret + fac * step_r)  # type: ignore[operator]
                        deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
                        cur_s_k = cur_s_k + (buf_g * deltas_k + buf_b)
                        spreads_g.append((cur_s_k / anchor.obs_std).std(dim=0, unbiased=False).mean(dim=-1))
                        fac *= gamma_f
                    assert head_ret is not None
                    final_z_k = self.world_model.encode(cur_s_k, detach=True)
                    desc_k = buf_desc.unsqueeze(0).expand(k, -1, -1)
                    head_ret = head_ret + fac * self.world_model.predict_values_k(final_z_k, desc_k)
                    v_now_g = self.world_model.mean_value(buf_cur_s, buf_desc).reshape(())
                    buf_out[0].copy_(v_now_g)
                    buf_out[1].copy_(head_ret.mean())
                    buf_out[2].copy_(head_ret.std(dim=0, unbiased=False).reshape(()))
                    buf_out[3].copy_(torch.stack(spreads_g, dim=0).mean(dim=0).reshape(()))

                graph = _capture_cuda_graph(wm_device, _body)
                runner = (graph, buf_start_s, buf_actions, buf_cur_s, buf_desc, buf_g, buf_b, buf_rew_off, buf_out)
                cache[key] = runner

            graph, buf_start_s, buf_actions, buf_cur_s, buf_desc, buf_g, buf_b, buf_rew_off, buf_out = runner
            assert self.residual_adapter._affine_gain is not None
            assert self.residual_adapter._affine_bias is not None
            buf_start_s.copy_(start_s)
            buf_actions.copy_(actions_t)
            buf_cur_s[0].copy_(cur_s)
            buf_desc.copy_(desc)
            buf_g.copy_(self.residual_adapter._affine_gain)
            buf_b.copy_(self.residual_adapter._affine_bias)
            buf_rew_off.fill_(float(reward_offset))
            graph.replay()
            v_now, pred_return, val_f, dyn_f = buf_out.cpu().tolist()
            raw_td_residual = abs(pred_return - (g_obs + factor_obs * v_now))
            raw_spread = self.calibrator.combine_spreads(
                w, np.array([val_f], dtype=np.float32), np.array([dyn_f], dtype=np.float32), self.uncertainty_source
            )
            threshold = float(self.calibrator.scale(w, np.array([pred_return]), raw_spread)[0])
            mean_dyn_rmse = (
                sum(self._dyn_rmse_window) / len(self._dyn_rmse_window)
                if len(self._dyn_rmse_window) == w
                else None
            )
            return raw_td_residual, threshold, pred_return, raw_td_residual, float(raw_spread[0]), mean_dyn_rmse

        cur_s_k = start_s.view(1, 1, -1).expand(k, 1, -1)
        head_returns: Tensor | None = None
        spreads: list[Tensor] = []
        factor = 1.0
        for step_i in range(w):
            act_k = actions_t[step_i].view(1, 1, -1).expand(k, 1, -1)
            z_k = self.world_model.encode(cur_s_k, detach=True)
            step_r = self.world_model.predict_rewards_k(z_k, act_k) + reward_offset
            head_returns = step_r if step_i == 0 else (head_returns + factor * step_r)  # type: ignore[operator]
            deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
            cur_s_k = cur_s_k + self.residual_adapter.apply_dynamics_correction(deltas_k, cur_s_k, act_k)
            spreads.append((cur_s_k / obs_std).std(dim=0, unbiased=False).mean(dim=-1))
            factor *= gamma_f

        assert head_returns is not None
        final_z_k = self.world_model.encode(cur_s_k, detach=True)
        desc_k = desc.unsqueeze(0).expand(k, -1, -1)
        head_returns = head_returns + factor * self.world_model.predict_values_k(final_z_k, desc_k)

        v_now_t = self.world_model.mean_value(cur_s.unsqueeze(0), desc).reshape(())
        val_spread_t = head_returns.std(dim=0, unbiased=False).reshape(())
        dyn_spread_t = torch.stack(spreads, dim=0).mean(dim=0).reshape(())
        v_now, pred_return, val_f, dyn_f = torch.stack(
            [v_now_t, head_returns.mean(), val_spread_t, dyn_spread_t]
        ).cpu().tolist()
        raw_td_residual = abs(pred_return - (g_obs + factor_obs * v_now))
        raw_spread = self.calibrator.combine_spreads(
            w, np.array([val_f], dtype=np.float32), np.array([dyn_f], dtype=np.float32), self.uncertainty_source
        )
        threshold = float(self.calibrator.scale(w, np.array([pred_return]), raw_spread)[0])
        mean_dyn_rmse = (
            sum(self._dyn_rmse_window) / len(self._dyn_rmse_window)
            if len(self._dyn_rmse_window) == w
            else None
        )
        return raw_td_residual, threshold, pred_return, raw_td_residual, float(raw_spread[0]), mean_dyn_rmse

    @torch.no_grad()
    def _compute_td_residual_details(
        self, current_state: Tensor
    ) -> tuple[float, float, float, float, float, float | None] | None:
        if self._active_niche != self.nominal_niche:
            adapted_details = self._compute_adapted_window_td_details(current_state)
            if adapted_details is not None:
                return adapted_details
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        cur_s = _align_flat_tensor(
            current_state, self.world_model.state_dim, "current_state", wm_device, wm_dtype
        )
        details = _compute_window_td_details(
            world_model=self.world_model,
            calibrator=self.calibrator,
            window=self._window,
            descriptor=self.archive_descriptors[self._active_niche],
            current_state=cur_s,
            config=self.config,
            uncertainty_source=self.uncertainty_source,
        )
        if details is None:
            return None
        raw_td_residual, threshold, pred_return, raw_spread_scalar = details
        td_residual = raw_td_residual
        w = self.config.online_window
        table = self.calibrator.get_table(w)
        mean_dyn_rmse: float | None = None
        if self.world_model.state_delta_anchor is not None and len(self._dyn_rmse_window) == w:
            mean_dyn_rmse = sum(self._dyn_rmse_window) / len(self._dyn_rmse_window)
            dyn_thr = table.dyn_rmse_threshold_for_pred(pred_return)
            if (
                self._active_niche == self.nominal_niche
                and dyn_thr is not None
                and mean_dyn_rmse > dyn_thr
            ):
                td_residual = max(td_residual, threshold * (mean_dyn_rmse / dyn_thr))
        return td_residual, threshold, pred_return, raw_td_residual, raw_spread_scalar, mean_dyn_rmse

    @torch.no_grad()
    def compute_td_residual(self, current_state: Tensor) -> tuple[float, float] | None:
        """Return (r_t, calibrated_threshold) once w executed transitions are buffered."""
        details = self._compute_td_residual_details(current_state)
        if details is None:
            return None
        return details[0], details[1]

    @torch.no_grad()
    def _evaluate_niche_pair(
        self, state: Tensor, active_niche: int
    ) -> tuple[float, float, float, float]:
        """Evaluate only [nominal_niche, active_niche] (2 niches) with bit-exact parity to _evaluate_niches."""
        if (
            "_evaluate_niches" in self.__dict__
            or type(self)._evaluate_niches is not DualProcessAgent._evaluate_niches
        ):
            q_np, u_cal = self._evaluate_niches(state)
            return (
                float(q_np[self.nominal_niche]),
                float(q_np[active_niche]),
                float(u_cal[self.nominal_niche]),
                float(u_cal[active_niche]),
            )

        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype)
        w = self.config.online_window
        all_descs = self._archive_descs_for(wm_device, wm_dtype)
        pair_descs = torch.stack([all_descs[self.nominal_niche], all_descs[active_niche]], dim=0)
        base_mod = self._nominal_policy_module()
        use_base_nominal = self.use_base_on_nominal and base_mod is not None
        anchor = self.world_model.state_delta_anchor

        if anchor is not None:
            k = self.world_model.config.ensemble_size
            adapted = bool(
                self._use_residual_adapter and self.residual_adapter.is_ready and self.residual_adapter.fit()
            )
            sel_horizon = 2 * w if adapted else w
            gamma_f = float(self.config.gamma)
            eta = self.adapted_niche_value_weight
            use_state_val = (
                self.world_model.use_state_anchored_value_spread(w)
                if hasattr(self.world_model, "use_state_anchored_value_spread")
                else True
            )
            use_graph = (
                _can_use_cuda_graph(
                    wm_device,
                    wm_dtype,
                    self.world_model,
                    anchor,
                    self.actor,
                    getattr(self.actor, "base_policy", None),
                    base_mod if use_base_nominal else None,
                )
                and (
                    not adapted
                    or (
                        self.residual_adapter._affine_gain is not None
                        and self.residual_adapter._affine_bias is not None
                    )
                )
            )
            if use_graph:
                key = (
                    "pair2",
                    _module_graph_version(self.world_model),
                    _module_graph_version(self.actor),
                    _module_graph_version(getattr(self.actor, "base_policy", None)),
                    _module_graph_version(base_mod) if use_base_nominal else 0,
                    adapted,
                    eta,
                    use_state_val,
                    w,
                    gamma_f,
                    wm_device,
                    wm_dtype,
                )
                runner = self._niche_eval_graphs.get(key)
                if runner is None:
                    if len(self._niche_eval_graphs) >= 12:
                        self._niche_eval_graphs.clear()
                    buf_s = torch.zeros((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                    buf_descs = torch.zeros((2, self.world_model.desc_dim), device=wm_device, dtype=wm_dtype)
                    buf_g = torch.ones((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                    buf_b = torch.zeros((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                    buf_out = torch.zeros((4, 2), device=wm_device, dtype=wm_dtype)
                    const_ones_g = torch.ones((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                    const_zeros_b = torch.zeros((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                    nom_uses_raw = bool(use_base_nominal and getattr(base_mod, "uses_raw_state", False))
                    act_scale = self.actor.action_scale
                    horizon_share = max(1.0 - (gamma_f ** sel_horizon), 1e-3)

                    def _body() -> None:
                        desc_k_w = buf_descs.unsqueeze(0).expand(k, -1, -1)
                        cur_s_k = buf_s.view(1, 1, -1).expand(k, 2, -1)
                        head_ret: Tensor | None = None
                        spreads_g: list[Tensor] = []
                        w_head_ret: Tensor | None = None
                        w_state_sp: Tensor | None = None
                        w_z_k_cached: Tensor | None = None
                        lat_z_k = (
                            None
                            if use_state_val
                            else self.world_model.encode_k(buf_s.unsqueeze(0)).expand(k, 2, -1)
                        )
                        lat_head_ret: Tensor | None = None
                        fac = 1.0
                        for step_idx in range(sel_horizon):
                            if step_idx == w and w_z_k_cached is not None:
                                cur_z_k = w_z_k_cached
                            else:
                                cur_z_k = self.world_model.encode(cur_s_k, detach=True)
                            cur_s_mean = cur_s_k.mean(dim=0)
                            cur_z_mean = cur_z_k.mean(dim=0)
                            act = self.actor(cur_z_mean, buf_descs, state=cur_s_mean)
                            if use_base_nominal:
                                assert base_mod is not None
                                if nom_uses_raw:
                                    s_nom = cur_s_mean[0:1]
                                    base_act = torch.clamp(base_mod(s_nom, state=s_nom), -act_scale, act_scale)
                                else:
                                    z_nom = cur_z_mean[0:1]
                                    base_act = torch.clamp(base_mod(z_nom), -act_scale, act_scale)
                                act = act.clone()
                                act[0] = base_act.squeeze(0)
                            act_k = act.unsqueeze(0).expand(k, -1, -1)
                            step_r = self.world_model.predict_rewards_k(cur_z_k, act_k)
                            head_ret = step_r if step_idx == 0 else (head_ret + fac * step_r)  # type: ignore[operator]
                            if not use_state_val and step_idx < w:
                                assert lat_z_k is not None
                                lat_r = self.world_model.predict_rewards_k(lat_z_k, act_k)
                                lat_head_ret = lat_r if step_idx == 0 else (lat_head_ret + fac * lat_r)  # type: ignore[operator]
                                lat_z_k = lat_z_k + self.world_model.dynamics_heads(torch.cat([lat_z_k, act_k], dim=-1))
                            deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
                            cur_s_k = cur_s_k + (buf_g * deltas_k + buf_b)
                            if step_idx < w:
                                spreads_g.append((cur_s_k / anchor.obs_std).std(dim=0, unbiased=False).mean(dim=-1))
                            fac *= gamma_f
                            if step_idx == w - 1:
                                w_z_k_cached = self.world_model.encode(cur_s_k, detach=True)
                                assert head_ret is not None
                                w_head_ret = head_ret + fac * self.world_model.predict_values_k(w_z_k_cached, desc_k_w)
                                w_state_sp = torch.stack(spreads_g, dim=0).mean(dim=0)
                                if not use_state_val:
                                    assert lat_z_k is not None
                                    assert lat_head_ret is not None
                                    lat_head_ret = lat_head_ret + fac * self.world_model.predict_values_k(
                                        lat_z_k, desc_k_w
                                    )
                        assert head_ret is not None
                        assert w_head_ret is not None
                        assert w_state_sp is not None
                        if adapted:
                            if eta == 0.0:
                                head_ret = head_ret / horizon_share
                            else:
                                end_z_k = self.world_model.encode(cur_s_k, detach=True)
                                head_ret = head_ret + (eta * fac) * self.world_model.predict_values_k(
                                    end_z_k, desc_k_w
                                )
                        else:
                            head_ret = w_head_ret
                        w_cal_ret = w_head_ret if use_state_val else lat_head_ret
                        assert w_cal_ret is not None
                        buf_out[0].copy_(head_ret.mean(dim=0))
                        buf_out[1].copy_(w_cal_ret.mean(dim=0))
                        buf_out[2].copy_(w_cal_ret.std(dim=0, unbiased=False))
                        buf_out[3].copy_(w_state_sp)

                    graph = _capture_cuda_graph(wm_device, _body)
                    runner = (graph, buf_s, buf_descs, buf_g, buf_b, buf_out, const_ones_g, const_zeros_b)
                    self._niche_eval_graphs[key] = runner

                graph, buf_s, buf_descs, buf_g, buf_b, buf_out, const_ones_g, const_zeros_b = runner
                buf_s.copy_(s)
                buf_descs.copy_(pair_descs)
                if adapted and self.residual_adapter._affine_gain is not None and self.residual_adapter._affine_bias is not None:
                    buf_g.copy_(self.residual_adapter._affine_gain)
                    buf_b.copy_(self.residual_adapter._affine_bias)
                else:
                    buf_g.copy_(const_ones_g)
                    buf_b.copy_(const_zeros_b)
                graph.replay()
                out_np = buf_out.cpu().numpy()
                q_np = out_np[0].astype(np.float64)
                w_mean_np = out_np[1].astype(np.float64)
                raw_spread = self.calibrator.combine_spreads(w, out_np[2], out_np[3], self.uncertainty_source)
                u_cal = self.calibrator.scale(w, w_mean_np, raw_spread)
                return float(q_np[0]), float(q_np[1]), float(u_cal[0]), float(u_cal[1])

            cur_s_k = s.view(1, 1, -1).expand(k, 2, -1)
            desc_k_w = pair_descs.unsqueeze(0).expand(k, -1, -1)
            head_returns: Tensor | None = None
            spreads: list[Tensor] = []
            w_head_returns: Tensor | None = None
            w_state_spread: Tensor | None = None
            w_z_k_cached: Tensor | None = None
            lat_z_k = (
                None if use_state_val else self.world_model.encode_k(s.unsqueeze(0)).expand(k, 2, -1)
            )
            lat_head_returns: Tensor | None = None
            obs_std = anchor.obs_std.to(device=wm_device, dtype=wm_dtype)
            factor = 1.0
            for step_idx in range(sel_horizon):
                if step_idx == w and w_z_k_cached is not None:
                    cur_z_k = w_z_k_cached
                else:
                    cur_z_k = self.world_model.encode(cur_s_k, detach=True)
                cur_s_mean = cur_s_k.mean(dim=0)
                cur_z_mean = cur_z_k.mean(dim=0)
                act = self._call_actor(cur_z_mean, pair_descs, state=cur_s_mean)
                if use_base_nominal:
                    base_act = self._call_base_policy(cur_z_mean[0:1], state=cur_s_mean[0:1])
                    act = act.clone()
                    act[0] = base_act.squeeze(0)
                act_k = act.unsqueeze(0).expand(k, -1, -1)
                step_r = self.world_model.predict_rewards_k(cur_z_k, act_k)
                head_returns = step_r if step_idx == 0 else (head_returns + factor * step_r)  # type: ignore[operator]
                if not use_state_val and step_idx < w:
                    assert lat_z_k is not None
                    lat_r = self.world_model.predict_rewards_k(lat_z_k, act_k)
                    lat_head_returns = lat_r if step_idx == 0 else (lat_head_returns + factor * lat_r)  # type: ignore[operator]
                    lat_z_k = lat_z_k + self.world_model.dynamics_heads(torch.cat([lat_z_k, act_k], dim=-1))
                deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
                if adapted:
                    cur_s_k = cur_s_k + self.residual_adapter.apply_dynamics_correction(deltas_k, cur_s_k, act_k)
                else:
                    cur_s_k = cur_s_k + deltas_k
                if step_idx < w:
                    spreads.append((cur_s_k / obs_std).std(dim=0, unbiased=False).mean(dim=-1))
                factor *= gamma_f
                if step_idx == w - 1:
                    w_z_k_cached = self.world_model.encode(cur_s_k, detach=True)
                    assert head_returns is not None
                    w_head_returns = head_returns + factor * self.world_model.predict_values_k(w_z_k_cached, desc_k_w)
                    w_state_spread = torch.stack(spreads, dim=0).mean(dim=0)
                    if not use_state_val:
                        assert lat_z_k is not None
                        assert lat_head_returns is not None
                        lat_head_returns = lat_head_returns + factor * self.world_model.predict_values_k(
                            lat_z_k, desc_k_w
                        )
            assert head_returns is not None
            assert w_head_returns is not None
            assert w_state_spread is not None
            if adapted:
                if eta == 0.0:
                    horizon_share = max(1.0 - (gamma_f ** sel_horizon), 1e-3)
                    head_returns = head_returns / horizon_share
                else:
                    end_z_k = self.world_model.encode(cur_s_k, detach=True)
                    head_returns = head_returns + (eta * factor) * self.world_model.predict_values_k(
                        end_z_k, desc_k_w
                    )
            else:
                head_returns = w_head_returns
            w_cal_returns = w_head_returns if use_state_val else lat_head_returns
            assert w_cal_returns is not None
            packed = torch.stack(
                [head_returns.mean(dim=0), w_cal_returns.mean(dim=0), w_cal_returns.std(dim=0, unbiased=False), w_state_spread],
                dim=0,
            ).cpu().numpy()
            q_np = packed[0].astype(np.float64)
            w_mean_np = packed[1].astype(np.float64)
            raw_spread = self.calibrator.combine_spreads(w, packed[2], packed[3], self.uncertainty_source)
            u_cal = self.calibrator.scale(w, w_mean_np, raw_spread)
            return float(q_np[0]), float(q_np[1]), float(u_cal[0]), float(u_cal[1])

        q_np, u_cal = self._evaluate_niches(s)
        return (
            float(q_np[self.nominal_niche]),
            float(q_np[active_niche]),
            float(u_cal[self.nominal_niche]),
            float(u_cal[active_niche]),
        )

    @torch.no_grad()
    def _evaluate_niches(
        self, state: Tensor
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate all archive niches over w steps in a single rollout pass."""
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype)
        w = self.config.online_window
        num_niches = self.archive_descriptors.shape[0]
        descs = self._archive_descs_for(wm_device, wm_dtype)
        base_mod = self._nominal_policy_module()
        use_base_nominal = self.use_base_on_nominal and base_mod is not None
        anchor = self.world_model.state_delta_anchor

        if anchor is not None:
            k = self.world_model.config.ensemble_size
            adapted = bool(
                self._use_residual_adapter and self.residual_adapter.is_ready and self.residual_adapter.fit()
            )
            sel_horizon = 2 * w if adapted else w
            # Scalar reward offset delta_r cancels identically in Tier-2 UCB argmax and must not shift Mondrian stratum lookup.
            gamma_f = float(self.config.gamma)
            eta = self.adapted_niche_value_weight
            use_state_val = (
                self.world_model.use_state_anchored_value_spread(w)
                if hasattr(self.world_model, "use_state_anchored_value_spread")
                else True
            )
            use_graph = (
                _can_use_cuda_graph(
                    wm_device,
                    wm_dtype,
                    self.world_model,
                    anchor,
                    self.actor,
                    getattr(self.actor, "base_policy", None),
                    base_mod if use_base_nominal else None,
                )
                and (
                    not adapted
                    or (
                        self.residual_adapter._affine_gain is not None
                        and self.residual_adapter._affine_bias is not None
                    )
                )
            )
            if use_graph:
                key = (
                    _module_graph_version(self.world_model),
                    _module_graph_version(self.actor),
                    _module_graph_version(getattr(self.actor, "base_policy", None)),
                    _module_graph_version(base_mod) if use_base_nominal else 0,
                    adapted,
                    eta,
                    use_state_val,
                    num_niches,
                    w,
                    gamma_f,
                    wm_device,
                    wm_dtype,
                )
                runner = self._niche_eval_graphs.get(key)
                if runner is None:
                    if len(self._niche_eval_graphs) >= 8:
                        self._niche_eval_graphs.clear()
                    buf_s = torch.zeros((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                    buf_g = torch.ones((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                    buf_b = torch.zeros((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                    buf_out = torch.zeros((4, num_niches), device=wm_device, dtype=wm_dtype)
                    const_ones_g = torch.ones((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                    const_zeros_b = torch.zeros((self.world_model.state_dim,), device=wm_device, dtype=wm_dtype)
                    desc_k_w = descs.unsqueeze(0).expand(k, -1, -1)
                    fwd_emb_fn = getattr(self.actor, "forward_with_desc_embed", None)
                    desc_emb_static = (
                        self.actor.desc_embed(descs).detach()
                        if (fwd_emb_fn is not None and hasattr(self.actor, "desc_embed"))
                        else None
                    )
                    nom_uses_raw = bool(use_base_nominal and getattr(base_mod, "uses_raw_state", False))
                    act_scale = self.actor.action_scale
                    horizon_share = max(1.0 - (gamma_f ** sel_horizon), 1e-3)

                    def _body() -> None:
                        cur_s_k = buf_s.view(1, 1, -1).expand(k, num_niches, -1)
                        head_ret: Tensor | None = None
                        spreads_g: list[Tensor] = []
                        w_head_ret: Tensor | None = None
                        w_state_sp: Tensor | None = None
                        w_z_k_cached: Tensor | None = None
                        lat_z_k = (
                            None
                            if use_state_val
                            else self.world_model.encode_k(buf_s.unsqueeze(0)).expand(k, num_niches, -1)
                        )
                        lat_head_ret: Tensor | None = None
                        fac = 1.0
                        for step_idx in range(sel_horizon):
                            if step_idx == w and w_z_k_cached is not None:
                                cur_z_k = w_z_k_cached
                            else:
                                cur_z_k = self.world_model.encode(cur_s_k, detach=True)
                            cur_s_mean = cur_s_k.mean(dim=0)
                            cur_z_mean = cur_z_k.mean(dim=0)
                            if fwd_emb_fn is not None and desc_emb_static is not None:
                                act = fwd_emb_fn(cur_z_mean, desc_emb_static, state=cur_s_mean)
                            else:
                                act = self.actor(cur_z_mean, descs, state=cur_s_mean)
                            if use_base_nominal:
                                assert base_mod is not None
                                if nom_uses_raw:
                                    s_nom = cur_s_mean[self.nominal_niche : self.nominal_niche + 1]
                                    base_act = torch.clamp(base_mod(s_nom, state=s_nom), -act_scale, act_scale)
                                else:
                                    z_nom = cur_z_mean[self.nominal_niche : self.nominal_niche + 1]
                                    base_act = torch.clamp(base_mod(z_nom), -act_scale, act_scale)
                                act = act.clone()
                                act[self.nominal_niche] = base_act.squeeze(0)
                            act_k = act.unsqueeze(0).expand(k, -1, -1)
                            step_r = self.world_model.predict_rewards_k(cur_z_k, act_k)
                            head_ret = step_r if step_idx == 0 else (head_ret + fac * step_r)  # type: ignore[operator]
                            if not use_state_val and step_idx < w:
                                assert lat_z_k is not None
                                lat_r = self.world_model.predict_rewards_k(lat_z_k, act_k)
                                lat_head_ret = lat_r if step_idx == 0 else (lat_head_ret + fac * lat_r)  # type: ignore[operator]
                                lat_z_k = lat_z_k + self.world_model.dynamics_heads(torch.cat([lat_z_k, act_k], dim=-1))
                            deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
                            cur_s_k = cur_s_k + (buf_g * deltas_k + buf_b)
                            if step_idx < w:
                                spreads_g.append((cur_s_k / anchor.obs_std).std(dim=0, unbiased=False).mean(dim=-1))
                            fac *= gamma_f
                            if step_idx == w - 1:
                                w_z_k_cached = self.world_model.encode(cur_s_k, detach=True)
                                assert head_ret is not None
                                w_head_ret = head_ret + fac * self.world_model.predict_values_k(w_z_k_cached, desc_k_w)
                                w_state_sp = torch.stack(spreads_g, dim=0).mean(dim=0)
                                if not use_state_val:
                                    assert lat_z_k is not None
                                    assert lat_head_ret is not None
                                    lat_head_ret = lat_head_ret + fac * self.world_model.predict_values_k(
                                        lat_z_k, desc_k_w
                                    )
                        assert head_ret is not None
                        assert w_head_ret is not None
                        assert w_state_sp is not None
                        if adapted:
                            if eta == 0.0:
                                head_ret = head_ret / horizon_share
                            else:
                                end_z_k = self.world_model.encode(cur_s_k, detach=True)
                                head_ret = head_ret + (eta * fac) * self.world_model.predict_values_k(
                                    end_z_k, desc_k_w
                                )
                        else:
                            head_ret = w_head_ret
                        w_cal_ret = w_head_ret if use_state_val else lat_head_ret
                        assert w_cal_ret is not None
                        buf_out[0].copy_(head_ret.mean(dim=0))
                        buf_out[1].copy_(w_cal_ret.mean(dim=0))
                        buf_out[2].copy_(w_cal_ret.std(dim=0, unbiased=False))
                        buf_out[3].copy_(w_state_sp)

                    graph = _capture_cuda_graph(wm_device, _body)
                    runner = (
                        graph,
                        buf_s,
                        buf_g,
                        buf_b,
                        buf_out,
                        const_ones_g,
                        const_zeros_b,
                        descs,
                        desc_k_w,
                        desc_emb_static,
                    )
                    self._niche_eval_graphs[key] = runner

                (
                    graph,
                    buf_s,
                    buf_g,
                    buf_b,
                    buf_out,
                    const_ones_g,
                    const_zeros_b,
                    _keep_descs,
                    _keep_desc_k_w,
                    _keep_desc_emb,
                ) = runner
                buf_s.copy_(s)
                if adapted and self.residual_adapter._affine_gain is not None and self.residual_adapter._affine_bias is not None:
                    buf_g.copy_(self.residual_adapter._affine_gain)
                    buf_b.copy_(self.residual_adapter._affine_bias)
                else:
                    buf_g.copy_(const_ones_g)
                    buf_b.copy_(const_zeros_b)
                graph.replay()
                out_np = buf_out.cpu().numpy()
                q_np = out_np[0].astype(np.float64)
                w_mean_np = out_np[1].astype(np.float64)
                raw_spread = self.calibrator.combine_spreads(w, out_np[2], out_np[3], self.uncertainty_source)
                u_cal = self.calibrator.scale(w, w_mean_np, raw_spread)
                return q_np, u_cal

            cur_s_k = s.view(1, 1, -1).expand(k, num_niches, -1)
            desc_k_w = descs.unsqueeze(0).expand(k, -1, -1)
            head_returns: Tensor | None = None
            spreads: list[Tensor] = []
            w_head_returns: Tensor | None = None
            w_state_spread: Tensor | None = None
            w_z_k_cached: Tensor | None = None
            lat_z_k = (
                None
                if use_state_val
                else self.world_model.encode_k(s.unsqueeze(0)).expand(k, num_niches, -1)
            )
            lat_head_returns: Tensor | None = None
            obs_std = anchor.obs_std.to(device=wm_device, dtype=wm_dtype)
            factor = 1.0
            for step_idx in range(sel_horizon):
                if step_idx == w and w_z_k_cached is not None:
                    cur_z_k = w_z_k_cached
                else:
                    cur_z_k = self.world_model.encode(cur_s_k, detach=True)
                cur_s_mean = cur_s_k.mean(dim=0)
                cur_z_mean = cur_z_k.mean(dim=0)
                act = self._call_actor(cur_z_mean, descs, state=cur_s_mean)
                if use_base_nominal:
                    base_act = self._call_base_policy(
                        cur_z_mean[self.nominal_niche : self.nominal_niche + 1],
                        state=cur_s_mean[self.nominal_niche : self.nominal_niche + 1],
                    )
                    act = act.clone()
                    act[self.nominal_niche] = base_act.squeeze(0)
                act_k = act.unsqueeze(0).expand(k, -1, -1)
                step_r = self.world_model.predict_rewards_k(cur_z_k, act_k)
                head_returns = step_r if step_idx == 0 else (head_returns + factor * step_r)  # type: ignore[operator]
                if not use_state_val and step_idx < w:
                    assert lat_z_k is not None
                    lat_r = self.world_model.predict_rewards_k(lat_z_k, act_k)
                    lat_head_returns = lat_r if step_idx == 0 else (lat_head_returns + factor * lat_r)  # type: ignore[operator]
                    lat_z_k = lat_z_k + self.world_model.dynamics_heads(torch.cat([lat_z_k, act_k], dim=-1))
                deltas_k = anchor.predict_deltas_per_head(cur_s_k, act_k)
                if adapted:
                    cur_s_k = cur_s_k + self.residual_adapter.apply_dynamics_correction(
                        deltas_k, cur_s_k, act_k
                    )
                else:
                    cur_s_k = cur_s_k + deltas_k
                if step_idx < w:
                    spreads.append((cur_s_k / obs_std).std(dim=0, unbiased=False).mean(dim=-1))
                factor *= gamma_f
                if step_idx == w - 1:
                    w_z_k_cached = self.world_model.encode(cur_s_k, detach=True)
                    assert head_returns is not None
                    w_head_returns = head_returns + factor * self.world_model.predict_values_k(w_z_k_cached, desc_k_w)
                    w_state_spread = torch.stack(spreads, dim=0).mean(dim=0)
                    if not use_state_val:
                        assert lat_z_k is not None
                        assert lat_head_returns is not None
                        lat_head_returns = lat_head_returns + factor * self.world_model.predict_values_k(
                            lat_z_k, desc_k_w
                        )

            assert head_returns is not None
            assert w_head_returns is not None
            assert w_state_spread is not None
            if adapted:
                if eta == 0.0:
                    # Under physics shift, nominal V_nom(s, c) reflects stale unperturbed physics and
                    # can outweigh adapted multi-step rewards by an order of magnitude. Rescale the
                    # adapted 2*w-step discounted reward sum to infinite-horizon return units
                    # (1 / (1 - gamma^{2w})) so it matches calibrated uncertainty u_cal directly.
                    horizon_share = max(1.0 - (gamma_f ** sel_horizon), 1e-3)
                    head_returns = head_returns / horizon_share
                else:
                    end_z_k = self.world_model.encode(cur_s_k, detach=True)
                    head_returns = head_returns + (eta * factor) * self.world_model.predict_values_k(
                        end_z_k, desc_k_w
                    )
            else:
                head_returns = w_head_returns

            w_cal_returns = w_head_returns if use_state_val else lat_head_returns
            assert w_cal_returns is not None
            packed = torch.stack(
                [head_returns.mean(dim=0), w_cal_returns.mean(dim=0), w_cal_returns.std(dim=0, unbiased=False), w_state_spread],
                dim=0,
            ).cpu().numpy()
            q_np = packed[0].astype(np.float64)
            w_mean_np = packed[1].astype(np.float64)
            raw_spread = self.calibrator.combine_spreads(w, packed[2], packed[3], self.uncertainty_source)
            u_cal = self.calibrator.scale(w, w_mean_np, raw_spread)
            return q_np, u_cal

        cur_z = self.world_model.encode(s.unsqueeze(0), detach=True).expand(num_niches, -1)
        actions_list: list[Tensor] = []
        s_step0 = s.unsqueeze(0).expand(num_niches, -1)
        for step in range(w):
            step_s = s_step0 if step == 0 else None
            act = self._call_actor(cur_z, descs, state=step_s)
            if use_base_nominal:
                base_s = None if step_s is None else step_s[self.nominal_niche : self.nominal_niche + 1]
                base_act = self._call_base_policy(
                    cur_z[self.nominal_niche : self.nominal_niche + 1], state=base_s
                )
                act = act.clone()
                act[self.nominal_niche] = base_act.squeeze(0)
            actions_list.append(act)
            cur_z = self.world_model.step_canonical_latent(cur_z, act)

        actions = torch.stack(actions_list, dim=1)
        stats = self.world_model.rollout_return_stats(
            s.unsqueeze(0).expand(num_niches, -1), actions, descs, gamma=self.config.gamma
        )
        raw_spread = self._select_raw_spread(stats.value_spread, stats.state_delta_spread)
        q_np = stats.mean_return.detach().cpu().numpy().astype(np.float64)
        u_cal = self.calibrator.scale(w, q_np, raw_spread)
        return q_np, u_cal

    @torch.no_grad()
    def _select_niche_ucb_with_scores(
        self,
        state: Tensor,
        tau_oos: float | None = None,
        exclude_niche: int | None = None,
        *,
        update_counts: bool = False,
    ) -> tuple[int, float, float, float]:
        """Single-pass UCB niche selection returning (best_idx, min_u_cal, best_ucb, current_ucb)."""
        q_np, u_cal = self._evaluate_niches(state)
        best_idx, min_u_cal, best_ucb, cur_ucb, _ = self.tier2_selector.select_backup(
            q_np,
            u_cal,
            step=self._step,
            active_niche=self._active_niche,
            tau_oos=tau_oos,
            exclude_niche=exclude_niche,
            update_counts=update_counts,
        )
        self._last_best_u_cal = float(u_cal[best_idx])
        return best_idx, min_u_cal, best_ucb, cur_ucb

    @torch.no_grad()
    def select_niche_ucb(
        self,
        state: Tensor,
        tau_oos: float | None = None,
        exclude_niche: int | None = None,
    ) -> tuple[int, float]:
        """Score all archive descriptors via w-step closed-loop rollouts of LatentActor."""
        best_idx, min_u_cal, _, _ = self._select_niche_ucb_with_scores(
            state, tau_oos=tau_oos, exclude_niche=exclude_niche, update_counts=True
        )
        return best_idx, min_u_cal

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
        base_mod = self._nominal_policy_module()
        if use_base_warmstart is None:
            nom_desc = self._archive_descs_for(wm_device, wm_dtype)[self.nominal_niche]
            use_base = bool(
                self.use_base_on_nominal
                and base_mod is not None
                and torch.allclose(desc, nom_desc, atol=1e-6)
            )
        else:
            use_base = bool(use_base_warmstart and self.use_base_on_nominal and base_mod is not None)

        apply_res = bool(
            use_adapter and self.residual_adapter.is_ready and self.residual_adapter.fit()
        )
        init_mean_fresh = _rollout_warmstart_policy_fast(
            self.world_model,
            s,
            self.config.mppi_horizon,
            base_policy=base_mod,
            actor=self.actor,
            descriptor=desc,
            use_base=use_base,
            action_scale=self.actor.action_scale,
            residual_adapter=self.residual_adapter,
            apply_res=apply_res,
            call_base_fn=self._call_base_policy,
            call_actor_fn=self._call_actor,
        )
        init_mean = init_mean_fresh.clone()
        if (
            self._prev_mppi_mean is not None
            and self._prev_mppi_mean.ndim == 2
            and self._prev_mppi_mean.shape[0] > 2
            and self._prev_mppi_mean.shape[1] == init_mean.shape[1]
            and self.config.mppi_receding_blend > 0.0
            and self.config.mppi_horizon > 1
        ):
            b = float(self.config.mppi_receding_blend)
            prev = (
                self._prev_mppi_mean
                if (self._prev_mppi_mean.device == init_mean.device and self._prev_mppi_mean.dtype == init_mean.dtype)
                else self._prev_mppi_mean.to(device=init_mean.device, dtype=init_mean.dtype)
            )
            avail = prev[2:]
            pad_len = (self.config.mppi_horizon - 1) - int(avail.shape[0])
            shifted_prev = torch.cat([avail, init_mean_fresh[-pad_len:]], dim=0)
            init_mean[1:] = (1.0 - b) * init_mean_fresh[1:] + b * shifted_prev
        eff_pw: float | None = None
        base_pw = float(self.config.mppi_action_prior_weight)
        if (
            self.config.mppi_prior_drift_decay > 0.0
            and apply_res
            and base_pw > 0.0
        ):
            delta_std = (
                self.world_model.state_delta_anchor.delta_std
                if self.world_model.state_delta_anchor is not None
                else None
            )
            norm_drift = self.residual_adapter.normalized_drift(delta_std=delta_std)
            eff_pw = base_pw / (
                1.0 + self.config.mppi_prior_drift_decay * (max(norm_drift - 0.5, 0.0) ** 2)
            )
        action, adapted, mean_plan = run_mppi_plan_with_mean(
            world_model=self.world_model,
            state=s,
            descriptor=desc,
            config=self.config,
            residual_adapter=self.residual_adapter,
            adapt_residual=use_adapter,
            beta_uncertainty=self.config.mppi_beta_uncertainty,
            action_scale=self.actor.action_scale,
            init_mean=init_mean,
            action_prior=init_mean_fresh,
            action_prior_weight=eff_pw,
        )
        self._prev_mppi_mean = mean_plan.detach()
        return action, adapted

    def _fill_s2_queue(self) -> None:
        self._s2_queue.clear()
        stride = self.config.s2_replan_stride
        if stride > 1 and self._prev_mppi_mean is not None:
            limit = min(stride, int(self._prev_mppi_mean.shape[0]))
            for idx in range(1, limit):
                self._s2_queue.append(self._prev_mppi_mean[idx].clone())

    def _clear_s2_state(self) -> None:
        self._prev_mppi_mean = None
        self._s2_queue.clear()
        self._last_s2_adapted = False
        self._last_alert_td = None
        self._last_alert_thresh = None

    def _commit_niche_switch(
        self,
        target_niche: int,
        s: Tensor,
        *,
        td_res: float | None,
        thresh: float | None,
        u_cal_val: float | None,
        t0: float,
    ) -> tuple[Tensor, StepInfo]:
        self.tier2_selector.commit_switch(target_niche)
        self._active_niche = target_niche
        self._switched_from_nominal = (self._active_niche != self.nominal_niche)
        self.shift_detector.clear_on_switch()
        self._clear_s2_state()
        action = self._system1_action(s, self._active_niche)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return action, StepInfo("niche_switch", self._active_niche, td_res, thresh, u_cal_val, False, elapsed_ms)

    @torch.no_grad()
    def act(self, state: Tensor) -> tuple[Tensor, StepInfo]:
        """Select action via fast System 1, zero-search UCB niche switch, or RA-MPPI."""
        t0 = time.perf_counter()
        wm_device, wm_dtype = _world_model_device_dtype(self.world_model)
        s = _align_flat_tensor(state, self.world_model.state_dim, "state", wm_device, wm_dtype, require_finite=True)
        self._step += 1
        device, dtype = wm_device, wm_dtype
        w = self.config.online_window
        on_nominal = self._active_niche == self.nominal_niche
        fast_surprise = self.shift_detector.is_fast_surprise(self._step, on_nominal)
        should_check = (len(self._window) >= w and self._steps_since_check >= w) or (
            fast_surprise and len(self._window) >= w
        )
        is_window_boundary = self._steps_since_check >= w
        details = self._compute_td_residual_details(s) if should_check else None
        if details is not None and is_window_boundary:
            self._steps_since_check = 0

        if details is None and fast_surprise:
            # Fast 2-step dynamics-surprise emergency latch before a full w-step window completes.
            table = self.calibrator.get_table(w)
            dyn_med = _table_cal_dyn_median(table)
            self.residual_adapter.flush_stale_nominal(
                dyn_med, min_keep=min(len(self._window), max(self._fast_surprise_streak, 2))
            )
            self._fast_surprise_streak = 0
            if (
                self._allow_niche_switch
                and not self._switched_from_nominal
                and self.archive_descriptors.shape[0] > 1
            ):
                tau_oos = self.config.tau_oos_multiplier * self.calibrator.u_max(w)
                self._last_best_u_cal = math.inf
                best_alt_idx, min_u_cal, best_alt_ucb, current_ucb = self._select_niche_ucb_with_scores(
                    s, tau_oos=tau_oos, exclude_niche=self._active_niche
                )
                if self.tier2_selector.should_switch(
                    best_alt_idx=best_alt_idx,
                    active_niche=self._active_niche,
                    nominal_niche=self.nominal_niche,
                    min_u_cal=min_u_cal,
                    best_u_cal=getattr(self, "_last_best_u_cal", min_u_cal),
                    tau_oos=tau_oos,
                    best_alt_ucb=best_alt_ucb,
                    current_ucb=current_ucb,
                ):
                    return self._commit_niche_switch(
                        best_alt_idx, s, td_res=None, thresh=None, u_cal_val=min_u_cal, t0=t0
                    )

            self._in_alert = True
            self._last_alert_td = None
            self._last_alert_thresh = None
            warm_niche = self.nominal_niche if self._switched_from_nominal else self._active_niche
            self._last_s2_warm_niche = warm_niche
            desc = self._archive_descs_for(device, dtype)[warm_niche]
            action, adapted = self.plan_mppi(
                s,
                desc,
                use_base_warmstart=(warm_niche == self.nominal_niche),
            )
            self._last_s2_adapted = adapted
            self._fill_s2_queue()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system2_ra_mppi", self._active_niche, None, None, None, adapted, elapsed_ms)

        if details is None:
            if self._in_alert:
                if self._s2_queue:
                    action = self._s2_queue.popleft()
                    if action.device != device or action.dtype != dtype:
                        action = action.to(device=device, dtype=dtype)
                    if self._prev_mppi_mean is not None and self._prev_mppi_mean.shape[0] > 1:
                        self._prev_mppi_mean = self._prev_mppi_mean[1:]
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return action, StepInfo(
                        "system2_ra_mppi",
                        self._active_niche,
                        self._last_alert_td,
                        self._last_alert_thresh,
                        None,
                        self._last_s2_adapted,
                        elapsed_ms,
                    )
                warm_niche = self._last_s2_warm_niche
                desc = self._archive_descs_for(device, dtype)[warm_niche]
                action, adapted = self.plan_mppi(
                    s,
                    desc,
                    use_base_warmstart=(warm_niche == self.nominal_niche),
                )
                self._last_s2_adapted = adapted
                self._fill_s2_queue()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return action, StepInfo(
                    "system2_ra_mppi",
                    self._active_niche,
                    self._last_alert_td,
                    self._last_alert_thresh,
                    None,
                    adapted,
                    elapsed_ms,
                )
            self._prev_mppi_mean = None
            action = self._system1_action(s, self._active_niche)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system1", self._active_niche, None, None, None, False, elapsed_ms)

        td_res, thresh, pred_ret, raw_td_res, raw_spread_scalar, mean_dyn_rmse = details
        table = self.calibrator.get_table(w)
        stratum_dyn_thr = table.dyn_rmse_threshold_for_pred(pred_ret)
        stratum_dyn_errs = table.dyn_errs_for_pred(pred_ret)
        stratum_dyn_q50 = _table_dyn_median(table, pred_ret, stratum_dyn_errs)
        stratum_dyn_q80 = (
            _table_dyn_q80(table, pred_ret, stratum_dyn_errs)
            if (on_nominal and stratum_dyn_q50 is not None and mean_dyn_rmse is not None)
            else None
        )
        if is_window_boundary:
            use_dyn_for_cusum = (
                self.config.detector_mode == "combined"
                and (mean_dyn_rmse is not None)
                and on_nominal
                and (table.cal_scores is None or self._step > 2 * w)
            )
            cusum_dyn_rmse = mean_dyn_rmse if use_dyn_for_cusum else None
            p_val = self.calibrator.conformal_p_value(
                w, pred_ret, raw_td_res, raw_spread_scalar, dyn_rmse=cusum_dyn_rmse
            )
            self.shift_detector.update_cusum(p_val)

        was_in_alert = self._in_alert
        confirmed_violation, single_violation, cusum_alert, severe_dyn_violation = (
            self.shift_detector.evaluate_window_alarm(
                on_nominal=on_nominal,
                td_res=td_res,
                thresh=thresh,
                mean_dyn_rmse=mean_dyn_rmse,
                stratum_dyn_thr=stratum_dyn_thr,
                stratum_dyn_q50=stratum_dyn_q50,
                stratum_dyn_q80=stratum_dyn_q80,
                step_dyn_thr=table.step_dyn_rmse_threshold,
                fast_surprise=fast_surprise,
            )
        )
        if was_in_alert and not confirmed_violation:
            self._clear_s2_state()

        if not confirmed_violation:
            if (not single_violation) and (not cusum_alert):
                if on_nominal:
                    self.shift_detector.tier3_stabilize_used = False
                nominal_physics_restored = (
                    stratum_dyn_q50 is None
                    or mean_dyn_rmse is None
                    or mean_dyn_rmse <= stratum_dyn_q50
                )
                tau_oos = self.config.tau_oos_multiplier * self.calibrator.u_max(w)
                if (
                    (self._active_niche != self.nominal_niche or self._switched_from_nominal)
                    and nominal_physics_restored
                ):
                    self._post_switch_clean_windows += 1
                    if self._post_switch_clean_windows >= self.config.rollback_clean_windows:
                        self._switched_from_nominal = False
                        if self._active_niche != self.nominal_niche and self._allow_niche_switch:
                            q_nom, q_act, u_nom, u_act = self._evaluate_niche_pair(s, self._active_niche)
                            if self.tier2_selector.nominal_beats_active_pair(
                                q_nom,
                                q_act,
                                u_nom,
                                u_act,
                                step=self._step,
                                nominal_niche=self.nominal_niche,
                                active_niche=self._active_niche,
                                tau_oos=tau_oos,
                            ):
                                return self._commit_niche_switch(
                                    self.nominal_niche,
                                    s,
                                    td_res=td_res,
                                    thresh=thresh,
                                    u_cal_val=u_nom,
                                    t0=t0,
                                )
                # Periodic 2-niche adapted nominal probing cures switch-lock under persistent moderate shifts
                # where nominal RMSE stays above q_50 yet nominal_policy outscores the active backup.
                if (
                    self.config.probe_nominal_every_windows > 0
                    and self._active_niche != self.nominal_niche
                    and self._allow_niche_switch
                ):
                    self.shift_detector.adapted_clean_windows += 1
                    if self.shift_detector.adapted_clean_windows >= self.config.probe_nominal_every_windows:
                        self.shift_detector.adapted_clean_windows = 0
                        q_nom, q_act, u_nom, u_act = self._evaluate_niche_pair(s, self._active_niche)
                        if self.tier2_selector.nominal_beats_active_pair(
                            q_nom,
                            q_act,
                            u_nom,
                            u_act,
                            step=self._step,
                            nominal_niche=self.nominal_niche,
                            active_niche=self._active_niche,
                            tau_oos=tau_oos,
                            margin=self.config.probe_nominal_margin,
                        ):
                            return self._commit_niche_switch(
                                self.nominal_niche,
                                s,
                                td_res=td_res,
                                thresh=thresh,
                                u_cal_val=u_nom,
                                t0=t0,
                            )
            self._clear_s2_state()
            action = self._system1_action(s, self._active_niche)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system1", self._active_niche, td_res, thresh, None, False, elapsed_ms)

        dyn_med = float(stratum_dyn_q50) if stratum_dyn_q50 is not None else 0.0

        # Optional Tier-3-first stabilization on non-severe nominal alarms before committing to Tier 2.
        use_tier3_first = (
            self.config.tier3_first_steps > 0
            and on_nominal
            and not self._switched_from_nominal
            and not was_in_alert
            and not fast_surprise
            and not severe_dyn_violation
            and not self.shift_detector.tier3_stabilize_used
        )
        if use_tier3_first or not self._allow_niche_switch or (
            self._switched_from_nominal and self._post_switch_clean_windows < self.config.rollback_clean_windows
        ):
            if use_tier3_first:
                self.shift_detector.tier3_stabilize_used = True
            if not self._in_alert:
                self.residual_adapter.flush_stale_nominal(dyn_med, min_keep=min(len(self._window), w))
            self._fast_surprise_streak = 0
            self._in_alert = True
            self._last_alert_td = td_res
            self._last_alert_thresh = thresh
            warm_niche = self._active_niche
            if self._switched_from_nominal and self._active_niche != self.nominal_niche:
                q_nom, q_act, u_nom, u_act = self._evaluate_niche_pair(s, self._active_niche)
                nom_s, act_s = self.tier2_selector.score_pair(
                    q_nom,
                    q_act,
                    u_nom,
                    u_act,
                    step=self._step,
                    nominal_niche=self.nominal_niche,
                    active_niche=self._active_niche,
                )
                if nom_s >= act_s:
                    warm_niche = self.nominal_niche
            self._last_s2_warm_niche = warm_niche
            desc = self._archive_descs_for(device, dtype)[warm_niche]
            action, adapted = self.plan_mppi(
                s,
                desc,
                use_base_warmstart=(warm_niche == self.nominal_niche),
            )
            self._last_s2_adapted = adapted
            self._fill_s2_queue()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return action, StepInfo("system2_ra_mppi", self._active_niche, td_res, thresh, None, adapted, elapsed_ms)

        if not self._in_alert:
            # Flush stale nominal transitions before fitting the residual adapter and scoring Tier-2 backups.
            self.residual_adapter.flush_stale_nominal(dyn_med, min_keep=min(len(self._window), w))

        tau_oos = self.config.tau_oos_multiplier * self.calibrator.u_max(w)
        exclude_niche = self._active_niche if self.archive_descriptors.shape[0] > 1 else None
        self._last_best_u_cal = math.inf
        best_alt_idx, min_u_cal, best_alt_ucb, current_ucb = self._select_niche_ucb_with_scores(
            s, tau_oos=tau_oos, exclude_niche=exclude_niche
        )

        if self.archive_descriptors.shape[0] > 1 and self.tier2_selector.should_switch(
            best_alt_idx=best_alt_idx,
            active_niche=self._active_niche,
            nominal_niche=self.nominal_niche,
            min_u_cal=min_u_cal,
            best_u_cal=getattr(self, "_last_best_u_cal", min_u_cal),
            tau_oos=tau_oos,
            best_alt_ucb=best_alt_ucb,
            current_ucb=current_ucb,
        ):
            return self._commit_niche_switch(
                best_alt_idx, s, td_res=td_res, thresh=thresh, u_cal_val=min_u_cal, t0=t0
            )

        self._fast_surprise_streak = 0
        self._in_alert = True
        self._last_alert_td = td_res
        self._last_alert_thresh = thresh
        warm_niche = best_alt_idx if (min_u_cal <= tau_oos and best_alt_ucb > current_ucb) else self._active_niche
        self._last_s2_warm_niche = warm_niche
        desc = self._archive_descs_for(device, dtype)[warm_niche]
        action, adapted = self.plan_mppi(
            s,
            desc,
            use_base_warmstart=(warm_niche == self.nominal_niche),
        )
        self._last_s2_adapted = adapted
        self._fill_s2_queue()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return action, StepInfo("system2_ra_mppi", self._active_niche, td_res, thresh, min_u_cal, adapted, elapsed_ms)
