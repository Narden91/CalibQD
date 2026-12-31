"""Zero-leakage offline episode data utilities and task descriptor hooks.

Minari is imported lazily inside ``load_minari_episodes`` so core ``calibqd``
remains independent of ``minari`` and ``mujoco``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import Tensor

try:
    from scipy.signal import lfilter as _scipy_lfilter
except ImportError:  # pragma: no cover - optional fast path
    _scipy_lfilter = None

Float32Array = NDArray[np.float32]
BoolArray = NDArray[np.bool_]
DescriptorFn = Callable[[Float32Array, Float32Array], Float32Array]
AuxFn = Callable[[Float32Array], Float32Array]

_DICT_OBS_KEY_ORDER: tuple[str, ...] = ("observation", "achieved_goal", "desired_goal")
_SUPPORTED_TASKS: tuple[str, ...] = ("walker2d", "hopper", "halfcheetah", "pen", "ant")
_DEPRECATED_ENV_ID_MAP: dict[str, str] = {"AdroitHandPen-v1": "AdroitHandPen-v2"}
_DISK_CACHE_SCHEMA_VERSION: int = 2
_LOCO_VEL_SCALE: float = 3.0
_LOCO_VEL_CENTER: float = 0.8
_LOCO_VEL_WIDTH: float = 1.2
_PEN_LOG_CENTER: float = 1.5
_PEN_LOG_WIDTH: float = 0.65
_EPISODE_MEM_CACHE: dict[
    tuple[tuple[str, ...], str, float, int | None, int],
    tuple[tuple[Episode, ...], str, dict[str, Any]],
] = {}


def clear_episode_cache() -> None:
    """Clear the process-local read-only Minari episode cache."""
    _EPISODE_MEM_CACHE.clear()


def _freeze_episode(ep: Episode) -> Episode:
    for arr in (
        ep.states,
        ep.actions,
        ep.rewards,
        ep.next_states,
        ep.dones,
        ep.mc_returns,
        ep.descriptor,
        ep.aux_targets,
    ):
        arr.setflags(write=False)
    return ep


@dataclass(frozen=True)
class Episode:
    """One complete offline trajectory with precomputed returns and invariants.

    ``aux_targets[t]`` corresponds to the post-transition state ``next_states[t]``
    so sampled windows align directly with ``ValueEnsemble.compute_loss``.
    """

    states: Float32Array       # [T, Ds]
    actions: Float32Array      # [T, Da]
    rewards: Float32Array      # [T]
    next_states: Float32Array  # [T, Ds]
    dones: BoolArray           # [T]
    mc_returns: Float32Array   # [T]
    descriptor: Float32Array   # [Dc]
    aux_targets: Float32Array  # [T, Daux]
    episode_id: str
    truncated: bool = False

    def __post_init__(self) -> None:
        if not self.episode_id:
            raise ValueError("episode_id must be a non-empty string.")
        if self.states.ndim != 2 or self.states.shape[0] < 1:
            raise ValueError(f"states must have shape [T, Ds] with T >= 1; got {self.states.shape}.")
        length = self.states.shape[0]
        if self.next_states.shape != self.states.shape:
            raise ValueError(f"next_states shape {self.next_states.shape} != states {self.states.shape}.")
        if self.actions.ndim != 2 or self.actions.shape[0] != length:
            raise ValueError(f"actions must have shape [{length}, Da]; got {self.actions.shape}.")
        if self.rewards.shape != (length,):
            raise ValueError(f"rewards must have shape ({length},); got {self.rewards.shape}.")
        if self.dones.shape != (length,):
            raise ValueError(f"dones must have shape ({length},); got {self.dones.shape}.")
        if self.mc_returns.shape != (length,):
            raise ValueError(f"mc_returns must have shape ({length},); got {self.mc_returns.shape}.")
        if self.descriptor.ndim != 1 or self.descriptor.shape[0] < 1:
            raise ValueError(f"descriptor must be a non-empty 1D array; got {self.descriptor.shape}.")
        if self.aux_targets.ndim != 2 or self.aux_targets.shape[0] != length:
            raise ValueError(f"aux_targets must have shape [{length}, Daux]; got {self.aux_targets.shape}.")

    def __len__(self) -> int:
        return int(self.states.shape[0])


@dataclass(frozen=True)
class EpisodeSplit:
    """Episode-disjoint train / calibration / test partition."""

    train: list[Episode]
    cal: list[Episode]
    test: list[Episode]


def compute_mc_returns(
    rewards: ArrayLike,
    gamma: float,
    truncated: bool = False,
) -> Float32Array:
    """Compute exact discounted return-to-go G_t, bootstrapping stationary tails on truncation."""
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must lie in (0, 1]; got {gamma}.")
    rew = np.asarray(rewards, dtype=np.float64).reshape(-1)
    if rew.size == 0:
        return np.empty(0, dtype=np.float32)
    if not np.all(np.isfinite(rew)):
        raise ValueError("rewards must contain only finite values.")

    if truncated and gamma < 1.0:
        tail_mean = float(np.mean(rew[-min(10, rew.size) :]))
        running = tail_mean / max(1.0 - gamma, 1e-6)
    else:
        running = 0.0
    if _scipy_lfilter is not None:
        rev = rew[::-1]
        if running != 0.0:
            filtered, _ = _scipy_lfilter(
                np.array([1.0], dtype=np.float64),
                np.array([1.0, -float(gamma)], dtype=np.float64),
                rev,
                zi=np.array([float(gamma) * running], dtype=np.float64),
            )
        else:
            filtered = _scipy_lfilter(
                np.array([1.0], dtype=np.float64),
                np.array([1.0, -float(gamma)], dtype=np.float64),
                rev,
            )
        return np.asarray(filtered[::-1], dtype=np.float32)
    out = np.empty(rew.shape[0], dtype=np.float64)
    for idx in range(rew.shape[0] - 1, -1, -1):
        running = float(rew[idx]) + gamma * running
        out[idx] = running
    return out.astype(np.float32)


def split_episodes(
    episodes: Sequence[Episode],
    train_frac: float = 0.80,
    cal_frac: float = 0.15,
    seed: int = 42,
) -> EpisodeSplit:
    """Deterministically partition episodes into pairwise-disjoint train/cal/test splits."""
    n_total = len(episodes)
    if n_total < 3:
        raise ValueError(f"Need at least 3 episodes for non-empty train/cal/test splits; got {n_total}.")
    if not (0.0 < train_frac < 1.0 and 0.0 < cal_frac < 1.0 and train_frac + cal_frac < 1.0):
        raise ValueError(
            f"Require 0 < train_frac, cal_frac and train_frac + cal_frac < 1; "
            f"got train_frac={train_frac}, cal_frac={cal_frac}."
        )

    all_ids = [ep.episode_id for ep in episodes]
    if len(set(all_ids)) != n_total:
        raise ValueError("Duplicate episode_id detected in input episodes.")

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_total)

    n_train = max(1, min(round(n_total * train_frac), n_total - 2))
    n_cal = max(1, min(round(n_total * cal_frac), n_total - n_train - 1))

    train = [episodes[int(i)] for i in order[:n_train]]
    cal = [episodes[int(i)] for i in order[n_train : n_train + n_cal]]
    test = [episodes[int(i)] for i in order[n_train + n_cal :]]

    if not train or not cal or not test:
        raise ValueError("Episode split produced an empty partition.")

    train_ids = {ep.episode_id for ep in train}
    cal_ids = {ep.episode_id for ep in cal}
    test_ids = {ep.episode_id for ep in test}
    if (train_ids & cal_ids) or (train_ids & test_ids) or (cal_ids & test_ids):
        raise ValueError("Episode split leaked shared episode_ids across train/cal/test.")

    return EpisodeSplit(train=train, cal=cal, test=test)


def _validate_state_action_pair(
    states: ArrayLike,
    actions: ArrayLike,
) -> tuple[Float32Array, Float32Array]:
    s = np.asarray(states, dtype=np.float32)
    a = np.asarray(actions, dtype=np.float32)
    if s.ndim != 2 or s.shape[0] < 1 or s.shape[1] < 2:
        raise ValueError(f"states must have shape [T, Ds] with T >= 1, Ds >= 2; got {s.shape}.")
    if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError(f"actions must have shape [T, Da] with T >= 1, Da >= 1; got {a.shape}.")
    return s, a


def locomotion_descriptor(states: ArrayLike, actions: ArrayLike) -> Float32Array:
    """Compute constraint-aligned [normalized forward velocity, RMS torque effort] in [0, 1]^2."""
    s, a = _validate_state_action_pair(states, actions)
    if s.shape[0] == a.shape[0] + 1:
        s = s[: a.shape[0]]
    # Verified live: Walker2d-v5 (17->8), Hopper-v5 (11->5), HalfCheetah-v5 (17->8) place qvel[0] at Ds // 2.
    vel_idx = s.shape[1] // 2
    mean_vel = float(np.mean(s[:, vel_idx]))
    vel_norm = 0.5 * (1.0 + math.tanh((math.asinh(mean_vel / _LOCO_VEL_SCALE) - _LOCO_VEL_CENTER) / _LOCO_VEL_WIDTH))
    effort = float(np.sqrt(np.mean(np.square(a)) + 1e-12))
    return np.clip(np.array([vel_norm, effort], dtype=np.float32), 0.0, 1.0)


def pen_descriptor(states: ArrayLike, actions: ArrayLike) -> Float32Array:
    """Compute [non-saturating log pen velocity, RMS action effort] in [0, 1]^2."""
    s, a = _validate_state_action_pair(states, actions)
    if s.shape[1] >= 33:
        s_steps = s[: a.shape[0]] if s.shape[0] == a.shape[0] + 1 else s
        # AdroitHandPen-v2 places pen linear + angular velocities at indices 27..32.
        motion = float(np.mean(np.linalg.norm(s_steps[:, 27:33], axis=-1)))
    elif s.shape[0] > 1:
        motion = float(np.mean(np.linalg.norm(np.diff(s, axis=0), axis=-1)))
    else:
        motion = float(np.linalg.norm(s[0]))
    motion_norm = 0.5 * (1.0 + math.tanh((math.log1p(max(motion, 0.0)) - _PEN_LOG_CENTER) / _PEN_LOG_WIDTH))
    effort = float(np.sqrt(np.mean(np.square(a)) + 1e-12))
    return np.clip(np.array([motion_norm, effort], dtype=np.float32), 0.0, 1.0)


def ant_descriptor(states: ArrayLike, actions: ArrayLike) -> Float32Array:
    """Compute [true +x front/back torque share, true +y left/right torque share] in [0, 1]^2.

    Verified live MuJoCo ``Ant-v5`` ``qpos0`` actuator->leg geometry (``mj_resetData`` + ``mj_forward``):
    ``(0,1)=leg4`` (+x=+0.2, -y=-0.2), ``(2,3)=leg1`` (+x=+0.2, +y=+0.2),
    ``(4,5)=leg2`` (-x=-0.2, +y=+0.2), ``(6,7)=leg3`` (-x=-0.2, -y=-0.2).
    Dim 0 measures true ``+x`` front (``0:4`` = leg4+leg1) vs ``-x`` back (``4:8`` = leg2+leg3).
    Dim 1 measures true ``+y`` left (``2:6`` = leg1+leg2) vs ``-y`` right (``(0,1,6,7)`` = leg4+leg3).
    """
    _s, a = _validate_state_action_pair(states, actions)
    if a.shape[1] >= 8:
        front = float(np.sqrt(np.mean(np.square(a[:, 0:4])) + 1e-12))
        back = float(np.sqrt(np.mean(np.square(a[:, 4:8])) + 1e-12))
        left = float(np.sqrt(np.mean(np.square(a[:, 2:6])) + 1e-12))
        right = float(np.sqrt(np.mean(np.square(a[:, (0, 1, 6, 7)])) + 1e-12))
        fb = front / (front + back + 1e-6)
        lr = left / (left + right + 1e-6)
    else:
        half = max(1, a.shape[1] // 2)
        left = float(np.sqrt(np.mean(np.square(a[:, :half])) + 1e-12))
        right = float(np.sqrt(np.mean(np.square(a[:, half:])) + 1e-12))
        fb = left / (left + right + 1e-6)
        lr = float(np.clip(np.sqrt(np.mean(np.square(a)) + 1e-12), 0.0, 1.0))
    return np.clip(np.array([fb, lr], dtype=np.float32), 0.0, 1.0)


def physical_to_descriptor_cap(task: str, dim: int, physical_value: float) -> float:
    """Bijectively map a physical Suite-A threshold onto its monotone [0, 1] descriptor cap."""
    val = float(physical_value)
    if not math.isfinite(val):
        raise ValueError(f"physical_value must be finite; got {physical_value}.")
    task_key = task.strip().lower()
    if dim not in (0, 1):
        raise ValueError(f"dim must be 0 or 1; got {dim}.")
    if task_key in {"walker2d", "hopper", "halfcheetah"}:
        if dim == 0:
            raw = 0.5 * (1.0 + math.tanh((math.asinh(val / _LOCO_VEL_SCALE) - _LOCO_VEL_CENTER) / _LOCO_VEL_WIDTH))
            return float(min(max(raw, 0.0), 1.0))
        return float(min(max(val, 0.0), 1.0))
    if task_key == "pen":
        if dim == 0:
            raw = 0.5 * (1.0 + math.tanh((math.log1p(max(val, 0.0)) - _PEN_LOG_CENTER) / _PEN_LOG_WIDTH))
            return float(min(max(raw, 0.0), 1.0))
        return float(min(max(val, 0.0), 1.0))
    if task_key == "ant":
        return float(min(max(val, 0.0), 1.0))
    raise ValueError(f"Unsupported task {task!r}. Expected one of {_SUPPORTED_TASKS}.")


def descriptor_to_physical(task: str, dim: int, desc_value: float) -> float:
    """Inverse of ``physical_to_descriptor_cap`` for reporting and math verification."""
    d = float(desc_value)
    if not math.isfinite(d) or not (0.0 <= d <= 1.0):
        raise ValueError(f"desc_value must lie in [0, 1]; got {desc_value}.")
    task_key = task.strip().lower()
    if dim not in (0, 1):
        raise ValueError(f"dim must be 0 or 1; got {dim}.")
    eps = 1e-7
    if task_key in {"walker2d", "hopper", "halfcheetah"}:
        if dim == 0:
            y = min(max(2.0 * d - 1.0, -1.0 + eps), 1.0 - eps)
            return float(_LOCO_VEL_SCALE * math.sinh(_LOCO_VEL_CENTER + _LOCO_VEL_WIDTH * math.atanh(y)))
        return d
    if task_key == "pen":
        if dim == 0:
            y = min(max(2.0 * d - 1.0, -1.0 + eps), 1.0 - eps)
            return float(math.expm1(_PEN_LOG_CENTER + _PEN_LOG_WIDTH * math.atanh(y)))
        return d
    if task_key == "ant":
        return d
    raise ValueError(f"Unsupported task {task!r}. Expected one of {_SUPPORTED_TASKS}.")


def extract_aux_targets(states: ArrayLike, task: str) -> Float32Array:
    """Extract [T, 2] physical invariants (height/velocity or pen height/speed) safely for Ds >= 2."""
    s = np.asarray(states, dtype=np.float32)
    if s.ndim != 2 or s.shape[0] < 1 or s.shape[1] < 2:
        raise ValueError(f"states must have shape [T, Ds] with T >= 1, Ds >= 2; got {s.shape}.")

    task_key = task.strip().lower()
    if task_key in {"walker2d", "hopper", "halfcheetah"}:
        height = s[:, 0]
        velocity = s[:, s.shape[1] // 2]
        return np.stack([height, velocity], axis=-1).astype(np.float32)
    if task_key == "ant":
        height = s[:, 0]
        vel_idx = 13 if s.shape[1] > 13 else s.shape[1] // 2
        velocity = s[:, vel_idx]
        return np.stack([height, velocity], axis=-1).astype(np.float32)
    if task_key == "pen":
        if s.shape[1] >= 33:
            pen_z = s[:, 26]
            pen_speed = np.linalg.norm(s[:, 27:33], axis=-1)
            return np.stack([pen_z, pen_speed], axis=-1).astype(np.float32)
        return np.asarray(s[:, :2], dtype=np.float32).copy()

    raise ValueError(f"Unsupported task {task!r}. Expected one of {_SUPPORTED_TASKS}.")


def get_task_hooks(task: str) -> tuple[DescriptorFn, AuxFn]:
    """Return (descriptor_fn, aux_fn) for a supported benchmark task."""
    task_key = task.strip().lower()
    if task_key in {"walker2d", "hopper", "halfcheetah"}:
        return locomotion_descriptor, partial(extract_aux_targets, task=task_key)
    if task_key == "ant":
        return ant_descriptor, partial(extract_aux_targets, task=task_key)
    if task_key == "pen":
        return pen_descriptor, partial(extract_aux_targets, task=task_key)
    raise ValueError(f"Unsupported task {task!r}. Expected one of {_SUPPORTED_TASKS}.")


def get_tensor_descriptor_fn(task: str) -> Callable[[Tensor, Tensor], Tensor]:
    """Return GPU-vectorized descriptor fn matching offline descriptors bit-for-bit on [..., T, D]."""
    task_key = task.strip().lower()
    if task_key in {"walker2d", "hopper", "halfcheetah"}:
        def _loco_tensor(states: Tensor, actions: Tensor) -> Tensor:
            vel_idx = states.shape[-1] // 2
            mean_vel = states[..., :-1, vel_idx].mean(dim=-1)
            vel_norm = 0.5 * (1.0 + torch.tanh((torch.asinh(mean_vel / _LOCO_VEL_SCALE) - _LOCO_VEL_CENTER) / _LOCO_VEL_WIDTH))
            effort = torch.sqrt(torch.mean(actions * actions, dim=(-2, -1)) + 1e-12)
            return torch.clamp(torch.stack([vel_norm, effort], dim=-1), 0.0, 1.0)
        _loco_tensor.requires_state_space = True  # type: ignore[attr-defined]
        return _loco_tensor
    if task_key == "ant":
        def _ant_tensor(states: Tensor, actions: Tensor) -> Tensor:
            del states
            if actions.shape[-1] >= 8:
                front = torch.sqrt(torch.mean(actions[..., 0:4] ** 2, dim=(-2, -1)) + 1e-12)
                back = torch.sqrt(torch.mean(actions[..., 4:8] ** 2, dim=(-2, -1)) + 1e-12)
                left = torch.sqrt(torch.mean(actions[..., 2:6] ** 2, dim=(-2, -1)) + 1e-12)
                right_a = torch.cat([actions[..., 0:2], actions[..., 6:8]], dim=-1)
                right = torch.sqrt(torch.mean(right_a * right_a, dim=(-2, -1)) + 1e-12)
                fb = front / (front + back + 1e-6)
                lr = left / (left + right + 1e-6)
            else:
                half = max(1, actions.shape[-1] // 2)
                left = torch.sqrt(torch.mean(actions[..., :half] ** 2, dim=(-2, -1)) + 1e-12)
                right = torch.sqrt(torch.mean(actions[..., half:] ** 2, dim=(-2, -1)) + 1e-12)
                fb = left / (left + right + 1e-6)
                lr = torch.clamp(torch.sqrt(torch.mean(actions * actions, dim=(-2, -1)) + 1e-12), 0.0, 1.0)
            return torch.clamp(torch.stack([fb, lr], dim=-1), 0.0, 1.0)
        _ant_tensor.requires_state_space = True  # type: ignore[attr-defined]
        return _ant_tensor
    if task_key == "pen":
        def _pen_tensor(states: Tensor, actions: Tensor) -> Tensor:
            if states.shape[-1] >= 33:
                motion = torch.linalg.norm(states[..., :-1, 27:33], dim=-1).mean(dim=-1)
            else:
                motion = torch.linalg.norm(states[..., 1:, :] - states[..., :-1, :], dim=-1).mean(dim=-1)
            motion_norm = 0.5 * (1.0 + torch.tanh((torch.log1p(torch.clamp(motion, min=0.0)) - _PEN_LOG_CENTER) / _PEN_LOG_WIDTH))
            effort = torch.sqrt(torch.mean(actions * actions, dim=(-2, -1)) + 1e-12)
            return torch.clamp(torch.stack([motion_norm, effort], dim=-1), 0.0, 1.0)
        _pen_tensor.requires_state_space = True  # type: ignore[attr-defined]
        return _pen_tensor
    raise ValueError(f"Unsupported task {task!r}. Expected one of {_SUPPORTED_TASKS}.")


def _ordered_dict_keys(obs_dict: Mapping[str, Any]) -> list[str]:
    ordered = [k for k in _DICT_OBS_KEY_ORDER if k in obs_dict]
    extras = sorted(k for k in obs_dict if k not in _DICT_OBS_KEY_ORDER)
    return ordered + extras


def _flatten_observation_sequence(observations: Any) -> Float32Array:
    """Flatten a trajectory observation sequence to [T+1, Ds] matching ``environments.flatten_observation``."""
    if isinstance(observations, Mapping):
        keys = _ordered_dict_keys(observations)
        if not keys:
            raise ValueError("Observation dict must contain at least one key.")
        parts: list[Float32Array] = []
        for key in keys:
            arr = np.asarray(observations[key], dtype=np.float32)
            parts.append(arr.reshape(-1, 1) if arr.ndim == 1 else arr.reshape(arr.shape[0], -1))
        lengths = {part.shape[0] for part in parts}
        if len(lengths) != 1:
            raise ValueError(f"Mismatched dict observation lengths across keys {keys}: {lengths}.")
        return np.concatenate(parts, axis=-1).astype(np.float32, copy=False)

    arr = np.asarray(observations, dtype=np.float32)
    return arr.reshape(-1, 1) if arr.ndim == 1 else arr.reshape(arr.shape[0], -1)


def _resolve_minari_env_spec(dataset: Any, dataset_id: str) -> tuple[str, dict[str, Any]]:
    """Prefer eval_env_spec over env_spec so D4RL evaluation tasks keep exact kwargs."""
    spec_obj = getattr(dataset, "spec", None)
    env_spec = (
        getattr(dataset, "eval_env_spec", None)
        or getattr(dataset, "_eval_env_spec", None)
        or getattr(spec_obj, "eval_env_spec", None)
        or getattr(dataset, "env_spec", None)
        or getattr(spec_obj, "env_spec", None)
    )
    if env_spec is None or not getattr(env_spec, "id", None):
        raise ValueError(f"Minari dataset {dataset_id!r} has no eval_env_spec or env_spec id.")
    raw_id = str(env_spec.id)
    env_id = _DEPRECATED_ENV_ID_MAP.get(raw_id, raw_id)
    raw_kwargs = getattr(env_spec, "kwargs", None)
    env_kwargs = dict(raw_kwargs) if isinstance(raw_kwargs, Mapping) else {}
    return env_id, env_kwargs


def _collect_minari_source_fingerprint(datasets: Sequence[Any]) -> list[list[Any]]:
    """Record (resolved_path, size, mtime_ns) of source Minari storage files for cache validation."""
    entries: list[list[Any]] = []
    for ds in datasets:
        storage = getattr(ds, "storage", None)
        data_path = getattr(storage, "data_path", None)
        if data_path is None:
            continue
        p = Path(data_path)
        if p.is_file():
            st = p.stat()
            entries.append([str(p.resolve()), int(st.st_size), int(st.st_mtime_ns)])
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file():
                    st = child.stat()
                    entries.append([str(child.resolve()), int(st.st_size), int(st.st_mtime_ns)])
    return entries


def _disk_cache_key(
    dataset_ids: Sequence[str],
    task: str,
    gamma: float,
    max_episodes: int | None,
    min_episode_length: int,
    source_files: list[list[Any]],
) -> str:
    payload = {
        "schema": _DISK_CACHE_SCHEMA_VERSION,
        "dataset_ids": list(dataset_ids),
        "task": task.strip().lower(),
        "gamma": float(gamma),
        "max_episodes": max_episodes,
        "min_episode_length": int(min_episode_length),
        "source_files": source_files,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_episodes_from_disk_cache(
    cache_dir: Path,
    cache_key: str,
) -> tuple[list[Episode], str, dict[str, Any]] | None:
    meta_path = cache_dir / f"{cache_key}.meta.json"
    npz_path = cache_dir / f"{cache_key}.npz"
    if not (meta_path.is_file() and npz_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            not isinstance(meta, Mapping)
            or meta.get("schema") != _DISK_CACHE_SCHEMA_VERSION
            or meta.get("cache_key") != cache_key
        ):
            return None
        episode_ids = meta["episode_ids"]
        env_id = str(meta["env_id"])
        env_kwargs = dict(meta.get("env_kwargs", {}))
        with np.load(npz_path, allow_pickle=False) as data:
            states_all = np.asarray(data["states"], dtype=np.float32)
            actions_all = np.asarray(data["actions"], dtype=np.float32)
            rewards_all = np.asarray(data["rewards"], dtype=np.float32)
            next_states_all = np.asarray(data["next_states"], dtype=np.float32)
            dones_all = np.asarray(data["dones"], dtype=np.bool_)
            mc_all = np.asarray(data["mc_returns"], dtype=np.float32)
            aux_all = np.asarray(data["aux_targets"], dtype=np.float32)
            descs_all = np.asarray(data["descriptors"], dtype=np.float32)
            offsets = np.asarray(data["offsets"], dtype=np.int64)
            truncated_all = (
                np.asarray(data["truncated"], dtype=np.bool_)
                if "truncated" in data.files
                else None
            )
        for arr in (
            states_all,
            actions_all,
            rewards_all,
            next_states_all,
            dones_all,
            mc_all,
            aux_all,
            descs_all,
        ):
            arr.setflags(write=False)
        if offsets.shape[0] != len(episode_ids) + 1:
            return None
        has_trunc = truncated_all is not None and truncated_all.shape[0] == len(episode_ids)
        episodes = [
            Episode(
                states=states_all[int(offsets[i]) : int(offsets[i + 1])],
                actions=actions_all[int(offsets[i]) : int(offsets[i + 1])],
                rewards=rewards_all[int(offsets[i]) : int(offsets[i + 1])],
                next_states=next_states_all[int(offsets[i]) : int(offsets[i + 1])],
                dones=dones_all[int(offsets[i]) : int(offsets[i + 1])],
                mc_returns=mc_all[int(offsets[i]) : int(offsets[i + 1])],
                descriptor=descs_all[i],
                aux_targets=aux_all[int(offsets[i]) : int(offsets[i + 1])],
                episode_id=str(episode_ids[i]),
                truncated=bool(truncated_all[i]) if has_trunc and truncated_all is not None else False,
            )
            for i in range(len(episode_ids))
        ]
        return episodes, env_id, env_kwargs
    except (OSError, KeyError, ValueError, json.JSONDecodeError):
        return None


def _save_episodes_to_disk_cache(
    cache_dir: Path,
    cache_key: str,
    episodes: Sequence[Episode],
    env_id: str,
    env_kwargs: Mapping[str, Any],
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / f"{cache_key}.meta.json"
    npz_path = cache_dir / f"{cache_key}.npz"
    offsets = np.zeros(len(episodes) + 1, dtype=np.int64)
    for idx, ep in enumerate(episodes):
        offsets[idx + 1] = offsets[idx] + len(ep)

    tmp_npz: Path | None = None
    tmp_meta: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=f".{cache_key}.", suffix=".npz.tmp", delete=False) as fh:
            tmp_npz = Path(fh.name)
            np.savez(
                fh,
                states=np.concatenate([ep.states for ep in episodes], axis=0),
                actions=np.concatenate([ep.actions for ep in episodes], axis=0),
                rewards=np.concatenate([ep.rewards for ep in episodes], axis=0),
                next_states=np.concatenate([ep.next_states for ep in episodes], axis=0),
                dones=np.concatenate([ep.dones for ep in episodes], axis=0),
                mc_returns=np.concatenate([ep.mc_returns for ep in episodes], axis=0),
                aux_targets=np.concatenate([ep.aux_targets for ep in episodes], axis=0),
                descriptors=np.stack([ep.descriptor for ep in episodes], axis=0),
                offsets=offsets,
                truncated=np.array([ep.truncated for ep in episodes], dtype=np.bool_),
            )
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_npz, npz_path)
        tmp_npz = None

        meta_payload = {
            "schema": _DISK_CACHE_SCHEMA_VERSION,
            "cache_key": cache_key,
            "env_id": env_id,
            "env_kwargs": dict(env_kwargs),
            "episode_ids": [ep.episode_id for ep in episodes],
        }
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=cache_dir, prefix=f".{cache_key}.", suffix=".json.tmp", delete=False
        ) as mfh:
            tmp_meta = Path(mfh.name)
            json.dump(meta_payload, mfh, allow_nan=False)
            mfh.flush()
            os.fsync(mfh.fileno())
        os.replace(tmp_meta, meta_path)
        tmp_meta = None
    except OSError:
        for stale in (tmp_npz, tmp_meta):
            if stale is not None and stale.exists():
                stale.unlink(missing_ok=True)


def load_minari_episodes(
    dataset_ids: Sequence[str],
    task: str,
    gamma: float = 0.99,
    max_episodes: int | None = None,
    download: bool = True,
    min_episode_length: int = 1,
    *,
    use_cache: bool = True,
    cache_dir: str | Path | None = None,
) -> tuple[list[Episode], str, dict[str, Any]]:
    """Load and combine one or more Minari datasets into typed ``Episode`` objects."""
    if not dataset_ids:
        raise ValueError("dataset_ids must be non-empty.")
    if max_episodes is not None and max_episodes < 1:
        raise ValueError(f"max_episodes must be >= 1 when set; got {max_episodes}.")
    if min_episode_length < 1:
        raise ValueError(f"min_episode_length must be >= 1; got {min_episode_length}.")

    task_key = task.strip().lower()
    mem_key = (tuple(dataset_ids), task_key, float(gamma), max_episodes, int(min_episode_length))
    if use_cache and mem_key in _EPISODE_MEM_CACHE:
        cached_eps, cached_env_id, cached_env_kwargs = _EPISODE_MEM_CACHE[mem_key]
        return list(cached_eps), cached_env_id, dict(cached_env_kwargs)

    import minari  # Lazy import keeps core calibqd independent of minari/mujoco.

    descriptor_fn, aux_fn = get_task_hooks(task)
    resolved_cache_dir: Path | None = None
    if use_cache:
        raw_cache_dir = cache_dir if cache_dir is not None else os.environ.get("CALIBQD_DATASET_CACHE_DIR")
        if raw_cache_dir:
            resolved_cache_dir = Path(raw_cache_dir)

    loaded_datasets = [minari.load_dataset(ds_id, download=download) for ds_id in dataset_ids]
    disk_key: str | None = None
    if resolved_cache_dir is not None:
        source_fp = _collect_minari_source_fingerprint(loaded_datasets)
        if source_fp:
            disk_key = _disk_cache_key(dataset_ids, task_key, gamma, max_episodes, min_episode_length, source_fp)
            disk_hit = _load_episodes_from_disk_cache(resolved_cache_dir, disk_key)
            if disk_hit is not None:
                hit_eps, hit_env_id, hit_env_kwargs = disk_hit
                _EPISODE_MEM_CACHE[mem_key] = (tuple(hit_eps), hit_env_id, dict(hit_env_kwargs))
                return hit_eps, hit_env_id, hit_env_kwargs

    episodes: list[Episode] = []
    env_id: str | None = None
    env_kwargs: dict[str, Any] = {}
    expected_dims: tuple[int, int] | None = None
    remaining = max_episodes

    for ds_idx, (dataset_id, dataset) in enumerate(zip(dataset_ids, loaded_datasets, strict=True)):
        if remaining is not None and remaining <= 0:
            break

        ds_env_id, ds_env_kwargs = _resolve_minari_env_spec(dataset, dataset_id)
        if env_id is None:
            env_id = ds_env_id
            env_kwargs = ds_env_kwargs
        elif ds_env_id != env_id:
            raise ValueError(
                f"Dataset {dataset_id!r} env_id {ds_env_id!r} does not match prior env_id {env_id!r}."
            )

        # Balance episode quota across combined multi-policy datasets when max_episodes is capped.
        quota = (
            math.ceil(remaining / (len(dataset_ids) - ds_idx))
            if remaining is not None
            else None
        )
        loaded_here = 0

        for raw_ep in dataset.iterate_episodes():
            if quota is not None and loaded_here >= quota:
                break

            rewards = np.asarray(raw_ep.rewards, dtype=np.float32).reshape(-1)
            length = int(rewards.shape[0])
            if length < min_episode_length:
                continue

            obs_seq = _flatten_observation_sequence(raw_ep.observations)
            if obs_seq.shape[0] != length + 1:
                raise ValueError(
                    f"Episode {raw_ep.id} in {dataset_id!r} has {obs_seq.shape[0]} observations "
                    f"for {length} rewards (expected {length + 1})."
                )

            actions_raw = np.asarray(raw_ep.actions, dtype=np.float32)
            actions = (
                actions_raw.reshape(-1, 1)
                if actions_raw.ndim == 1
                else actions_raw.reshape(actions_raw.shape[0], -1)
            )
            if actions.shape[0] != length:
                raise ValueError(
                    f"Episode {raw_ep.id} in {dataset_id!r} has {actions.shape[0]} actions "
                    f"for {length} rewards."
                )

            dims = (int(obs_seq.shape[1]), int(actions.shape[1]))
            if expected_dims is None:
                expected_dims = dims
            elif dims != expected_dims:
                raise ValueError(
                    f"Dataset {dataset_id!r} dims {dims} do not match prior dims {expected_dims}."
                )

            if not (np.all(np.isfinite(obs_seq)) and np.all(np.isfinite(actions)) and np.all(np.isfinite(rewards))):
                raise ValueError(f"Non-finite values in {dataset_id!r} episode {raw_ep.id}.")

            states = obs_seq[:-1].copy()
            next_states = obs_seq[1:].copy()
            terms = np.asarray(raw_ep.terminations, dtype=np.bool_).reshape(-1)
            truncs = np.asarray(raw_ep.truncations, dtype=np.bool_).reshape(-1)
            dones = np.logical_or(terms, truncs)
            is_truncated = bool(truncs[-1] and not terms[-1])

            mc_returns = compute_mc_returns(rewards, gamma=gamma, truncated=is_truncated)
            descriptor = np.asarray(descriptor_fn(obs_seq, actions), dtype=np.float32)
            aux_targets = np.asarray(aux_fn(next_states), dtype=np.float32)

            episodes.append(
                _freeze_episode(
                    Episode(
                        states=states,
                        actions=actions,
                        rewards=rewards,
                        next_states=next_states,
                        dones=dones,
                        mc_returns=mc_returns,
                        descriptor=descriptor,
                        aux_targets=aux_targets,
                        episode_id=f"{dataset_id}::ep_{raw_ep.id}",
                        truncated=is_truncated,
                    )
                )
            )
            loaded_here += 1

        if remaining is not None:
            remaining -= loaded_here

    if not episodes or env_id is None:
        raise ValueError(
            f"No valid episodes (len >= {min_episode_length}) loaded from datasets: {list(dataset_ids)}."
        )
    if use_cache:
        _EPISODE_MEM_CACHE[mem_key] = (tuple(episodes), env_id, dict(env_kwargs))
        if resolved_cache_dir is not None and disk_key is not None:
            _save_episodes_to_disk_cache(resolved_cache_dir, disk_key, episodes, env_id, env_kwargs)
    return episodes, env_id, env_kwargs


def _extract_horizon_slice(
    ep: Episode,
    start: int,
    horizon: int,
    descriptor_fn: DescriptorFn | None,
    gamma: float = 0.99,
) -> tuple[
    Float32Array,
    Float32Array,
    Float32Array,
    Float32Array,
    np.float32,
    Float32Array,
    Float32Array,
]:
    end = start + horizon
    states_win = np.concatenate([ep.states[start:end], ep.next_states[end - 1 : end]], axis=0)
    actions_win = ep.actions[start:end]
    rewards_win = ep.rewards[start:end]
    mc_start = np.float32(ep.mc_returns[start])

    # ValueEnsemble supervises V(z_{t+k}, c) with G_{t+k} for k = 1..H.
    if end < len(ep):
        mc_win = ep.mc_returns[start + 1 : end + 1]
    else:
        mc_win = np.empty(horizon, dtype=np.float32)
        if horizon > 1:
            mc_win[:-1] = ep.mc_returns[start + 1 : len(ep)]
        tail_rem = float(ep.mc_returns[-1] - ep.rewards[-1])
        mc_win[-1] = np.float32(tail_rem / gamma) if abs(tail_rem) > 1e-5 else np.float32(0.0)

    aux_win = ep.aux_targets[start:end]
    desc = (
        np.asarray(descriptor_fn(states_win, actions_win), dtype=np.float32)
        if descriptor_fn is not None
        else ep.descriptor
    )
    return states_win, actions_win, rewards_win, mc_win, mc_start, aux_win, desc


def _collate_slices(
    items: list[
        tuple[
            Float32Array,
            Float32Array,
            Float32Array,
            Float32Array,
            np.float32,
            Float32Array,
            Float32Array,
        ]
    ],
    device: torch.device,
) -> dict[str, Tensor]:
    states = np.stack([it[0] for it in items], axis=0)
    actions = np.stack([it[1] for it in items], axis=0)
    rewards = np.stack([it[2] for it in items], axis=0)
    mc_returns = np.stack([it[3] for it in items], axis=0)
    mc_returns_start = np.asarray([it[4] for it in items], dtype=np.float32)
    aux_targets = np.stack([it[5] for it in items], axis=0)
    descriptors = np.stack([it[6] for it in items], axis=0)
    return {
        "states": torch.as_tensor(states, dtype=torch.float32, device=device),
        "actions": torch.as_tensor(actions, dtype=torch.float32, device=device),
        "rewards": torch.as_tensor(rewards, dtype=torch.float32, device=device),
        "mc_returns": torch.as_tensor(mc_returns, dtype=torch.float32, device=device),
        "mc_returns_start": torch.as_tensor(mc_returns_start, dtype=torch.float32, device=device),
        "aux_targets": torch.as_tensor(aux_targets, dtype=torch.float32, device=device),
        "descriptors": torch.as_tensor(descriptors, dtype=torch.float32, device=device),
    }


def filter_top_return_episodes(
    episodes: Sequence[Episode],
    top_quantile: float = 0.30,
    min_episodes: int = 20,
) -> list[Episode]:
    """Select the highest-return episodes strictly from the caller-provided sequence."""
    if not episodes:
        raise ValueError("episodes must be non-empty.")
    if not math.isfinite(top_quantile) or not (0.0 < top_quantile <= 1.0):
        raise ValueError(f"top_quantile must lie in (0, 1]; got {top_quantile}.")
    if min_episodes < 1:
        raise ValueError(f"min_episodes must be >= 1; got {min_episodes}.")
    if len(episodes) <= min_episodes or top_quantile >= 1.0:
        return list(episodes)

    returns = [float(np.sum(ep.rewards)) for ep in episodes]
    keep_count = min(len(episodes), max(min_episodes, math.ceil(len(episodes) * top_quantile)))
    ranked = sorted(range(len(episodes)), key=lambda i: returns[i], reverse=True)
    keep_indices = set(ranked[:keep_count])
    return [ep for idx, ep in enumerate(episodes) if idx in keep_indices]


def sample_uniform_states(
    episodes: Sequence[Episode],
    max_states: int,
    rng: np.random.Generator,
) -> Float32Array:
    """Sample states uniformly across all episodes and timesteps."""
    if not episodes:
        raise ValueError("episodes must be non-empty.")
    if max_states < 1:
        raise ValueError(f"max_states must be >= 1; got {max_states}.")
    all_states = np.concatenate([ep.states for ep in episodes], axis=0)
    if all_states.shape[0] <= max_states:
        return all_states
    idx = rng.choice(all_states.shape[0], size=max_states, replace=False)
    return all_states[idx]


def sample_uniform_state_actions(
    episodes: Sequence[Episode],
    max_samples: int,
    rng: np.random.Generator,
) -> tuple[Float32Array, Float32Array]:
    """Sample paired (state, action) transitions uniformly across episodes."""
    if not episodes:
        raise ValueError("episodes must be non-empty.")
    if max_samples < 1:
        raise ValueError(f"max_samples must be >= 1; got {max_samples}.")
    states = np.concatenate([ep.states for ep in episodes], axis=0)
    actions = np.concatenate([ep.actions for ep in episodes], axis=0)
    if states.shape[0] <= max_samples:
        return states, actions
    idx = rng.choice(states.shape[0], size=max_samples, replace=False)
    return states[idx], actions[idx]


def sample_uniform_transitions(
    episodes: Sequence[Episode],
    max_samples: int,
    rng: np.random.Generator,
    *,
    ignore_timeouts: bool = False,
) -> tuple[Float32Array, Float32Array, Float32Array, Float32Array, NDArray[np.bool_]]:
    """Sample paired (s, a, r, s', done) transitions uniformly across training episodes.

    When ``ignore_timeouts=True``, clears ``done[-1]`` on time-limit-truncated episodes
    (``ep.truncated is True``) so Q-learning backups bootstrap cleanly across time limits.
    """
    if not episodes:
        raise ValueError("episodes must be non-empty.")
    if max_samples < 1:
        raise ValueError(f"max_samples must be >= 1; got {max_samples}.")
    states = np.concatenate([ep.states for ep in episodes], axis=0)
    actions = np.concatenate([ep.actions for ep in episodes], axis=0)
    rewards = np.concatenate([ep.rewards for ep in episodes], axis=0)
    next_states = np.concatenate([ep.next_states for ep in episodes], axis=0)
    if ignore_timeouts:
        dones_parts: list[NDArray[np.bool_]] = []
        for ep in episodes:
            d = np.array(ep.dones, dtype=np.bool_, copy=True)
            if d.size > 0 and d[-1] and ep.truncated:
                d[-1] = False
            dones_parts.append(d)
        dones = np.concatenate(dones_parts, axis=0)
    else:
        dones = np.concatenate([ep.dones for ep in episodes], axis=0)
    if states.shape[0] <= max_samples:
        return states, actions, rewards, next_states, dones
    idx = rng.choice(states.shape[0], size=max_samples, replace=False)
    return states[idx], actions[idx], rewards[idx], next_states[idx], dones[idx]


def _window_mean_from_cumsum(prefix: NDArray[np.float64], starts: NDArray[np.intp], ends: NDArray[np.intp]) -> NDArray[np.float64]:
    counts = np.maximum(ends - starts, 1).astype(np.float64)
    return (prefix[ends] - prefix[starts]) / counts


def _batch_episode_descriptors(
    ep: Episode,
    t_arr: NDArray[np.intp],
    horizon: int,
    descriptor_fn: DescriptorFn,
) -> Float32Array | None:
    """Vectorized O(T) prefix-sum H-step descriptors for built-in physical descriptor hooks."""
    t_len = len(ep)
    ends = np.minimum(t_arr + horizon, t_len)
    if descriptor_fn is locomotion_descriptor and ep.states.shape[1] >= 2:
        vel_idx = ep.states.shape[1] // 2
        v_pre = np.concatenate(([0.0], np.cumsum(ep.states[:, vel_idx].astype(np.float64))))
        a2_pre = np.concatenate(([0.0], np.cumsum(np.mean(ep.actions.astype(np.float64) ** 2, axis=1))))
        mean_vel = _window_mean_from_cumsum(v_pre, t_arr, ends)
        vel_norm = 0.5 * (
            1.0 + np.tanh((np.arcsinh(mean_vel / _LOCO_VEL_SCALE) - _LOCO_VEL_CENTER) / _LOCO_VEL_WIDTH)
        )
        effort = np.sqrt(np.maximum(_window_mean_from_cumsum(a2_pre, t_arr, ends), 0.0) + 1e-12)
        return np.clip(np.column_stack([vel_norm, effort]), 0.0, 1.0).astype(np.float32)
    if descriptor_fn is pen_descriptor and ep.states.shape[1] >= 33:
        spd = np.linalg.norm(ep.states[:, 27:33].astype(np.float64), axis=-1)
        m_pre = np.concatenate(([0.0], np.cumsum(spd)))
        a2_pre = np.concatenate(([0.0], np.cumsum(np.mean(ep.actions.astype(np.float64) ** 2, axis=1))))
        motion = _window_mean_from_cumsum(m_pre, t_arr, ends)
        motion_norm = 0.5 * (1.0 + np.tanh((np.log1p(np.maximum(motion, 0.0)) - _PEN_LOG_CENTER) / _PEN_LOG_WIDTH))
        effort = np.sqrt(np.maximum(_window_mean_from_cumsum(a2_pre, t_arr, ends), 0.0) + 1e-12)
        return np.clip(np.column_stack([motion_norm, effort]), 0.0, 1.0).astype(np.float32)
    if descriptor_fn is ant_descriptor and ep.actions.shape[1] >= 8:
        a2 = ep.actions.astype(np.float64) ** 2
        f_pre = np.concatenate(([0.0], np.cumsum(np.mean(a2[:, 0:4], axis=1))))
        b_pre = np.concatenate(([0.0], np.cumsum(np.mean(a2[:, 4:8], axis=1))))
        l_pre = np.concatenate(([0.0], np.cumsum(np.mean(a2[:, 2:6], axis=1))))
        r_pre = np.concatenate(([0.0], np.cumsum(np.mean(a2[:, (0, 1, 6, 7)], axis=1))))
        front = np.sqrt(np.maximum(_window_mean_from_cumsum(f_pre, t_arr, ends), 0.0) + 1e-12)
        back = np.sqrt(np.maximum(_window_mean_from_cumsum(b_pre, t_arr, ends), 0.0) + 1e-12)
        left = np.sqrt(np.maximum(_window_mean_from_cumsum(l_pre, t_arr, ends), 0.0) + 1e-12)
        right = np.sqrt(np.maximum(_window_mean_from_cumsum(r_pre, t_arr, ends), 0.0) + 1e-12)
        fb = front / (front + back + 1e-6)
        lr = left / (left + right + 1e-6)
        return np.clip(np.column_stack([fb, lr]), 0.0, 1.0).astype(np.float32)
    return None


def sample_uniform_transitions_with_descriptors(
    episodes: Sequence[Episode],
    max_samples: int,
    rng: np.random.Generator,
    *,
    horizon: int = 25,
    descriptor_fn: DescriptorFn | None = None,
    ignore_timeouts: bool = True,
) -> tuple[Float32Array, Float32Array, Float32Array, Float32Array, NDArray[np.bool_], Float32Array]:
    """Sample (s, a, r, s', done, d_local) transitions with H-step local descriptors for RvS."""
    if not episodes:
        raise ValueError("episodes must be non-empty.")
    if max_samples < 1 or horizon < 1:
        raise ValueError("max_samples and horizon must be >= 1.")
    total = sum(len(ep) for ep in episodes)
    take = min(int(max_samples), total)
    ep_starts = np.cumsum([0] + [len(ep) for ep in episodes])
    flat_idx = rng.choice(total, size=take, replace=False) if take < total else np.arange(total)
    ep_ids = np.searchsorted(ep_starts[1:], flat_idx, side="right")

    s_dim = int(episodes[0].states.shape[1])
    a_dim = int(episodes[0].actions.shape[1])
    d_dim = int(episodes[0].descriptor.shape[0])
    s_out = np.empty((take, s_dim), dtype=np.float32)
    a_out = np.empty((take, a_dim), dtype=np.float32)
    r_out = np.empty((take,), dtype=np.float32)
    ns_out = np.empty((take, s_dim), dtype=np.float32)
    done_out = np.empty((take,), dtype=np.bool_)
    desc_out = np.empty((take, d_dim), dtype=np.float32)

    order = np.argsort(ep_ids, kind="stable")
    sorted_ep_ids = ep_ids[order]
    split_pts = np.flatnonzero(np.diff(sorted_ep_ids)) + 1
    groups = np.split(order, split_pts) if order.size > 0 else []
    for out_indices in groups:
        e_i = int(ep_ids[out_indices[0]])
        ep = episodes[e_i]
        t_arr = (flat_idx[out_indices] - ep_starts[e_i]).astype(np.intp)
        s_out[out_indices] = ep.states[t_arr]
        a_out[out_indices] = ep.actions[t_arr]
        r_out[out_indices] = ep.rewards[t_arr]
        ns_out[out_indices] = ep.next_states[t_arr]
        d_slice = ep.dones[t_arr].astype(np.bool_, copy=True)
        if ignore_timeouts and ep.truncated:
            d_slice[t_arr == (len(ep) - 1)] = False
        done_out[out_indices] = d_slice
        if descriptor_fn is None:
            desc_out[out_indices] = ep.descriptor
        else:
            vec_desc = _batch_episode_descriptors(ep, t_arr, horizon, descriptor_fn)
            if vec_desc is not None:
                desc_out[out_indices] = vec_desc
            else:
                for out_i, t in zip(out_indices, t_arr, strict=True):
                    end_t = min(int(t) + horizon, len(ep))
                    desc_out[out_i] = np.asarray(
                        descriptor_fn(ep.states[int(t) : end_t], ep.actions[int(t) : end_t]), dtype=np.float32
                    )
    return s_out, a_out, r_out, ns_out, done_out, desc_out


def compute_train_desc_ranges(
    episodes: Sequence[Episode],
    *,
    q_lo: float = 0.02,
    q_hi: float = 0.98,
    pad_frac: float = 0.05,
    min_span: float = 0.05,
    clip_bounds: tuple[float, float] = (0.0, 1.0),
    horizon: int | None = None,
    descriptor_fn: DescriptorFn | None = None,
    rng: np.random.Generator | None = None,
    samples_per_episode: int = 2,
) -> tuple[tuple[float, float], ...]:
    """Fit QD archive descriptor ranges strictly from training-split quantiles.

    When ``horizon`` and ``descriptor_fn`` are provided, computes quantiles over matched
    H-step trajectory slices (both t=0 and mid-episode starts) so grid bounds match online QD
    rollouts instead of full-episode averages.
    """
    if not episodes:
        raise ValueError("episodes must be non-empty.")
    if not (0.0 <= q_lo < q_hi <= 1.0):
        raise ValueError(f"Require 0 <= q_lo < q_hi <= 1; got ({q_lo}, {q_hi}).")
    if min_span <= 0.0 or not math.isfinite(min_span):
        raise ValueError(f"min_span must be finite and positive; got {min_span}.")
    if horizon is not None and descriptor_fn is not None:
        h = int(horizon)
        gen = rng if rng is not None else np.random.default_rng(0)
        slice_descs: list[np.ndarray] = []
        for ep in episodes:
            t_len = int(ep.actions.shape[0])
            if t_len < h:
                slice_descs.append(np.asarray(ep.descriptor, dtype=np.float64))
                continue
            # Always include t=0 plus random mid-episode H-step slices matching mixed-start QD rollouts.
            starts = [0]
            max_start = t_len - h
            if max_start > 0 and samples_per_episode > 1:
                extra = gen.integers(1, max_start + 1, size=samples_per_episode - 1)
                starts.extend(int(st) for st in extra)
            for st in starts:
                s_sl = ep.states[st : st + h]
                a_sl = ep.actions[st : st + h]
                slice_descs.append(np.asarray(descriptor_fn(s_sl, a_sl), dtype=np.float64))
        descs = np.stack(slice_descs, axis=0)
    else:
        descs = np.stack([np.asarray(ep.descriptor, dtype=np.float64) for ep in episodes], axis=0)
    lo_clip, hi_clip = float(clip_bounds[0]), float(clip_bounds[1])
    ranges: list[tuple[float, float]] = []
    for d_idx in range(descs.shape[1]):
        col = descs[:, d_idx]
        lo = float(np.quantile(col, q_lo))
        hi = float(np.quantile(col, q_hi))
        span = max(hi - lo, min_span)
        pad = pad_frac * span
        c = 0.5 * (lo + hi)
        r_lo = max(lo_clip, min(lo - pad, c - 0.5 * min_span))
        r_hi = min(hi_clip, max(hi + pad, c + 0.5 * min_span))
        if r_hi - r_lo < 1e-4:
            r_lo, r_hi = lo_clip, hi_clip
        ranges.append((float(r_lo), float(r_hi)))
    return tuple(ranges)


def measure_descriptor_coverage(
    subset_episodes: Sequence[Episode],
    full_episodes: Sequence[Episode],
    *,
    grid_bins: int = 5,
) -> float:
    """Return fraction of occupied training descriptor bins covered by subset_episodes."""
    if not subset_episodes or not full_episodes:
        raise ValueError("subset_episodes and full_episodes must be non-empty.")
    if grid_bins < 1:
        raise ValueError(f"grid_bins must be >= 1; got {grid_bins}.")
    full_d = np.stack([np.asarray(ep.descriptor, dtype=np.float64) for ep in full_episodes], axis=0)
    sub_d = np.stack([np.asarray(ep.descriptor, dtype=np.float64) for ep in subset_episodes], axis=0)
    edges = [
        np.quantile(full_d[:, j], np.linspace(0.0, 1.0, grid_bins + 1)[1:-1])
        for j in range(full_d.shape[1])
    ]

    def _bin_keys(arr: np.ndarray) -> set[tuple[int, ...]]:
        cols = [np.searchsorted(edges[j], arr[:, j], side="right") for j in range(arr.shape[1])]
        return {tuple(int(cols[j][i]) for j in range(arr.shape[1])) for i in range(arr.shape[0])}

    full_bins = _bin_keys(full_d)
    if not full_bins:
        return 0.0
    return float(len(full_bins & _bin_keys(sub_d)) / len(full_bins))


def sample_return_weighted_state_actions(
    episodes: Sequence[Episode],
    max_samples: int,
    rng: np.random.Generator,
    *,
    grid_bins: int = 5,
    beta: float = 1.5,
    weight_clip: tuple[float, float] = (0.2, 5.0),
) -> tuple[Float32Array, Float32Array, Float32Array]:
    """Sample (states, actions, weights) with behavior-stratified return weighting strictly on train data.

    Bins episodes across a coarse quantile grid in descriptor space so every behavioral mode stays
    represented while higher-return episodes within each mode receive exponentially higher weight.
    """
    if not episodes:
        raise ValueError("episodes must be non-empty.")
    if max_samples < 1:
        raise ValueError(f"max_samples must be >= 1; got {max_samples}.")
    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError(f"beta must be finite and non-negative; got {beta}.")

    descs = np.stack([np.asarray(ep.descriptor, dtype=np.float64) for ep in episodes], axis=0)
    ep_returns = np.asarray([float(np.sum(ep.rewards)) for ep in episodes], dtype=np.float64)
    edges = [
        np.quantile(descs[:, j], np.linspace(0.0, 1.0, grid_bins + 1)[1:-1])
        for j in range(descs.shape[1])
    ]
    bin_cols = [np.searchsorted(edges[j], descs[:, j], side="right") for j in range(descs.shape[1])]
    bin_groups: dict[tuple[int, ...], list[int]] = {}
    for idx in range(len(episodes)):
        key = tuple(int(bin_cols[j][idx]) for j in range(descs.shape[1]))
        bin_groups.setdefault(key, []).append(idx)

    global_mean = float(np.mean(ep_returns))
    global_std = max(float(np.std(ep_returns)), 1e-6)
    ep_weights = np.ones(len(episodes), dtype=np.float64)
    w_lo, w_hi = float(weight_clip[0]), float(weight_clip[1])
    for idxs in bin_groups.values():
        if len(idxs) >= 3:
            r_bin = ep_returns[idxs]
            mu = float(np.mean(r_bin))
            sd = max(float(np.std(r_bin)), 1e-6)
        else:
            mu, sd = global_mean, global_std
        for i in idxs:
            z = (ep_returns[i] - mu) / sd
            ep_weights[i] = float(np.clip(math.exp(beta * float(np.clip(z, -4.0, 4.0))), w_lo, w_hi))

    states = np.concatenate([ep.states for ep in episodes], axis=0)
    actions = np.concatenate([ep.actions for ep in episodes], axis=0)
    weights = np.concatenate(
        [np.full(ep.states.shape[0], ep_weights[i], dtype=np.float32) for i, ep in enumerate(episodes)],
        axis=0,
    )
    if states.shape[0] <= max_samples:
        return states, actions, weights
    idx = rng.choice(states.shape[0], size=max_samples, replace=False)
    return states[idx], actions[idx], weights[idx]


def sample_initial_states(
    episodes: Sequence[Episode],
    count: int,
    rng: np.random.Generator,
) -> Float32Array:
    """Sample episode launch states (t=0) without replacement."""
    if not episodes:
        raise ValueError("episodes must be non-empty.")
    if count < 1:
        raise ValueError(f"count must be >= 1; got {count}.")
    n_pick = min(count, len(episodes))
    idx = rng.choice(len(episodes), size=n_pick, replace=False)
    return np.stack([episodes[int(i)].states[0] for i in idx], axis=0).astype(np.float32)


def sample_mixed_states(
    episodes: Sequence[Episode],
    count: int,
    horizon: int,
    rng: np.random.Generator,
    min_start_step: int = 20,
) -> Float32Array:
    """Sample mid-episode states t in [min(min_start_step, max(0, len(ep)-horizon)), len(ep)-horizon]."""
    if not episodes:
        raise ValueError("episodes must be non-empty.")
    if count < 1:
        raise ValueError(f"count must be >= 1; got {count}.")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1; got {horizon}.")
    if min_start_step < 0:
        raise ValueError(f"min_start_step must be >= 0; got {min_start_step}.")

    replace = count > len(episodes)
    ep_indices = rng.choice(len(episodes), size=count, replace=replace)
    picked: list[Float32Array] = []
    for ep_idx in ep_indices:
        ep = episodes[int(ep_idx)]
        max_start = max(0, len(ep) - horizon)
        min_start = min(min_start_step, max_start)
        t = min_start if max_start <= min_start else int(rng.integers(min_start, max_start + 1))
        picked.append(ep.states[t])
    return np.stack(picked, axis=0).astype(np.float32)


def sample_calibration_slices(
    episodes: Sequence[Episode],
    horizon: int,
    rng: np.random.Generator,
    device: torch.device,
    descriptor_fn: DescriptorFn | None = None,
    start_at_zero: bool = False,
    gamma: float = 0.99,
) -> dict[str, Tensor]:
    """Sample strictly ONE independent H-step slice per eligible episode ([C12] exchangeability)."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1; got {horizon}.")
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must lie in (0, 1]; got {gamma}.")

    eligible = [ep for ep in episodes if len(ep) >= horizon]
    if not eligible:
        raise ValueError(f"No episodes have length >= horizon ({horizon}).")

    items = []
    for ep in eligible:
        start = 0 if start_at_zero else int(rng.integers(0, len(ep) - horizon + 1))
        items.append(_extract_horizon_slice(ep, start, horizon, descriptor_fn, gamma=gamma))
    return _collate_slices(items, device=device)


class FastHorizonSampler:
    """Contiguous GPU/CPU trajectory buffer sampling H-step windows in < 1 ms."""

    def __init__(
        self,
        episodes: Sequence[Episode],
        horizon: int,
        device: torch.device,
        tensor_descriptor_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
        seed: int = 42,
        gamma: float = 0.99,
    ) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1; got {horizon}.")
        if not 0.0 < gamma <= 1.0:
            raise ValueError(f"gamma must lie in (0, 1]; got {gamma}.")
        eligible = [ep for ep in episodes if len(ep) >= horizon]
        if not eligible:
            raise ValueError(f"No episodes have length >= horizon ({horizon}).")

        self.horizon = horizon
        self.device = device
        self.tensor_descriptor_fn = tensor_descriptor_fn
        self._gen = torch.Generator(device=device)
        self._gen.manual_seed(seed)

        first = eligible[0]
        state_dim = int(first.states.shape[1])
        action_dim = int(first.actions.shape[1])
        aux_dim = int(first.aux_targets.shape[1])
        desc_dim = int(first.descriptor.shape[0])

        total_rows = sum(len(ep) + 1 for ep in eligible)
        total_starts = sum(len(ep) - horizon + 1 for ep in eligible)

        states_buf = np.empty((total_rows, state_dim), dtype=np.float32)
        actions_buf = np.zeros((total_rows, action_dim), dtype=np.float32)
        rewards_buf = np.zeros(total_rows, dtype=np.float32)
        mc_buf = np.empty(total_rows, dtype=np.float32)
        aux_buf = np.zeros((total_rows, aux_dim), dtype=np.float32)
        ep_descs_buf = np.empty((len(eligible), desc_dim), dtype=np.float32)
        valid_starts_buf = np.empty(total_starts, dtype=np.int64)
        valid_ep_ids_buf = np.empty(total_starts, dtype=np.int64)

        offset = 0
        start_pos = 0
        for ep_idx, ep in enumerate(eligible):
            t_len = len(ep)
            end = offset + t_len
            states_buf[offset:end] = ep.states
            states_buf[end] = ep.next_states[-1]
            actions_buf[offset:end] = ep.actions
            rewards_buf[offset:end] = ep.rewards
            mc_buf[offset:end] = ep.mc_returns
            tail_rem = float(ep.mc_returns[-1] - ep.rewards[-1])
            mc_buf[end] = np.float32(tail_rem / gamma) if abs(tail_rem) > 1e-5 else np.float32(0.0)
            aux_buf[offset:end] = ep.aux_targets
            ep_descs_buf[ep_idx] = ep.descriptor

            n_starts = t_len - horizon + 1
            valid_starts_buf[start_pos : start_pos + n_starts] = np.arange(offset, offset + n_starts, dtype=np.int64)
            valid_ep_ids_buf[start_pos : start_pos + n_starts] = ep_idx
            start_pos += n_starts
            offset += t_len + 1

        self.states = torch.as_tensor(states_buf, dtype=torch.float32, device=device)
        self.actions = torch.as_tensor(actions_buf, dtype=torch.float32, device=device)
        self.rewards = torch.as_tensor(rewards_buf, dtype=torch.float32, device=device)
        self.mc_returns = torch.as_tensor(mc_buf, dtype=torch.float32, device=device)
        self.aux_targets = torch.as_tensor(aux_buf, dtype=torch.float32, device=device)
        self.ep_descriptors = torch.as_tensor(ep_descs_buf, dtype=torch.float32, device=device)
        self.valid_starts = torch.as_tensor(valid_starts_buf, dtype=torch.long, device=device)
        self.valid_ep_ids = torch.as_tensor(valid_ep_ids_buf, dtype=torch.long, device=device)
        self._hp1_offsets = torch.arange(horizon + 1, dtype=torch.long, device=device)

    def sample(self, batch_size: int) -> dict[str, Tensor]:
        pick = torch.randint(0, self.valid_starts.shape[0], (batch_size,), generator=self._gen, device=self.device)
        starts = self.valid_starts[pick]
        idx_hp1 = starts.unsqueeze(1) + self._hp1_offsets.unsqueeze(0)
        idx_h = idx_hp1[:, :-1]

        states_win = self.states[idx_hp1]
        actions_win = self.actions[idx_h]
        rewards_win = self.rewards[idx_h]
        mc_all = self.mc_returns[idx_hp1]
        aux_win = self.aux_targets[idx_h]
        if self.tensor_descriptor_fn is not None:
            descs = self.tensor_descriptor_fn(states_win, actions_win)
        else:
            descs = self.ep_descriptors[self.valid_ep_ids[pick]]

        return {
            "states": states_win,
            "actions": actions_win,
            "rewards": rewards_win,
            "mc_returns": mc_all[:, 1:],
            "mc_returns_start": mc_all[:, 0],
            "aux_targets": aux_win,
            "descriptors": descs,
        }
