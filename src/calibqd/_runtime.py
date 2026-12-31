"""Shared tensor alignment, device/dtype resolution, and CUDA-Graph helpers."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from calibqd.world_model import ValueEnsemble, cuda_graph_capture_guard

_MAX_EVAL_GRAPH_CACHE_ENTRIES = 24


def apply_torch_thread_env() -> None:
    """Honor TORCH_NUM_THREADS (or OMP_NUM_THREADS) and TORCH_NUM_INTEROP_THREADS."""
    raw_intra = os.environ.get("TORCH_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS")
    if raw_intra:
        n_intra = int(raw_intra)
        if n_intra >= 1:
            torch.set_num_threads(n_intra)
    raw_interop = os.environ.get("TORCH_NUM_INTEROP_THREADS")
    if raw_interop:
        n_interop = int(raw_interop)
        if n_interop >= 1:
            with contextlib.suppress(RuntimeError):
                torch.set_num_interop_threads(n_interop)
    elif raw_intra:
        with contextlib.suppress(RuntimeError):
            torch.set_num_interop_threads(1)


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

