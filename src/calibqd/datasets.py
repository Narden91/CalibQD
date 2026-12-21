"""Zero-leakage offline episode data utilities and task descriptor hooks.

Minari is imported lazily inside ``load_minari_episodes`` so core ``calibqd``
remains independent of ``minari`` and ``mujoco``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import Tensor

Float32Array = NDArray[np.float32]
BoolArray = NDArray[np.bool_]
DescriptorFn = Callable[[Float32Array, Float32Array], Float32Array]
AuxFn = Callable[[Float32Array], Float32Array]

_DICT_OBS_KEY_ORDER: tuple[str, ...] = ("observation", "achieved_goal", "desired_goal")
_SUPPORTED_TASKS: tuple[str, ...] = ("walker2d", "hopper", "halfcheetah", "pen")
_DEPRECATED_ENV_ID_MAP: dict[str, str] = {"AdroitHandPen-v1": "AdroitHandPen-v2"}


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

    out = np.empty(rew.shape[0], dtype=np.float64)
    if truncated and gamma < 1.0:
        tail_mean = float(np.mean(rew[-min(10, rew.size) :]))
        running = tail_mean / max(1.0 - gamma, 1e-6)
    else:
        running = 0.0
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
    """Compute stationary [normalized torso pitch, normalized RMS torque effort] in [0, 1]^2."""
    s, a = _validate_state_action_pair(states, actions)
    if s.shape[0] == a.shape[0] + 1:
        s = s[: a.shape[0]]
    # Walker2d, Hopper, and HalfCheetah all place torso pitch (rooty angle) at index 1.
    mean_pitch = float(np.mean(s[:, 1]))
    pitch_norm = 0.5 * (1.0 + math.tanh((mean_pitch + 0.05) / 0.30))
    effort = float(np.sqrt(np.mean(np.square(a))))
    effort_norm = 0.5 * (1.0 + math.tanh((effort - 0.68) / 0.12))
    return np.clip(np.array([pitch_norm, effort_norm], dtype=np.float32), 0.0, 1.0)


def pen_descriptor(states: ArrayLike, actions: ArrayLike) -> Float32Array:
    """Compute [normalized pen velocity magnitude, normalized action effort] in [0, 1]^2."""
    s, a = _validate_state_action_pair(states, actions)
    if s.shape[1] >= 33:
        s_steps = s[: a.shape[0]] if s.shape[0] == a.shape[0] + 1 else s
        # AdroitHandPen-v2 places pen linear + angular velocities at indices 27..32.
        motion = float(np.mean(np.linalg.norm(s_steps[:, 27:33], axis=-1)))
    elif s.shape[0] > 1:
        motion = float(np.mean(np.linalg.norm(np.diff(s, axis=0), axis=-1)))
    else:
        motion = float(np.linalg.norm(s[0]))
    motion_norm = math.tanh(motion / 3.0)
    effort = float(np.sqrt(np.mean(np.square(a))))
    return np.clip(np.array([motion_norm, effort], dtype=np.float32), 0.0, 1.0)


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
    if task_key == "pen":
        return pen_descriptor, partial(extract_aux_targets, task=task_key)
    raise ValueError(f"Unsupported task {task!r}. Expected one of {_SUPPORTED_TASKS}.")


def get_tensor_descriptor_fn(task: str) -> Callable[[Tensor, Tensor], Tensor]:
    """Return GPU-vectorized descriptor fn matching offline descriptors bit-for-bit on [..., T, D]."""
    task_key = task.strip().lower()
    if task_key in {"walker2d", "hopper", "halfcheetah"}:
        def _loco_tensor(states: Tensor, actions: Tensor) -> Tensor:
            mean_pitch = states[..., :-1, 1].mean(dim=-1)
            pitch_norm = 0.5 * (1.0 + torch.tanh((mean_pitch + 0.05) / 0.30))
            effort = torch.sqrt(torch.mean(actions * actions, dim=(-2, -1)) + 1e-12)
            effort_norm = 0.5 * (1.0 + torch.tanh((effort - 0.68) / 0.12))
            return torch.clamp(torch.stack([pitch_norm, effort_norm], dim=-1), 0.0, 1.0)
        _loco_tensor.requires_state_space = True  # type: ignore[attr-defined]
        return _loco_tensor
    if task_key == "pen":
        def _pen_tensor(states: Tensor, actions: Tensor) -> Tensor:
            if states.shape[-1] >= 33:
                motion = torch.linalg.norm(states[..., :-1, 27:33], dim=-1).mean(dim=-1)
            else:
                motion = torch.linalg.norm(states[..., 1:, :] - states[..., :-1, :], dim=-1).mean(dim=-1)
            motion_norm = torch.tanh(motion / 3.0)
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


def load_minari_episodes(
    dataset_ids: Sequence[str],
    task: str,
    gamma: float = 0.99,
    max_episodes: int | None = None,
    download: bool = True,
    min_episode_length: int = 1,
) -> tuple[list[Episode], str, dict[str, Any]]:
    """Load and combine one or more Minari datasets into typed ``Episode`` objects."""
    if not dataset_ids:
        raise ValueError("dataset_ids must be non-empty.")
    if max_episodes is not None and max_episodes < 1:
        raise ValueError(f"max_episodes must be >= 1 when set; got {max_episodes}.")
    if min_episode_length < 1:
        raise ValueError(f"min_episode_length must be >= 1; got {min_episode_length}.")

    import minari  # Lazy import keeps core calibqd independent of minari/mujoco.

    descriptor_fn, aux_fn = get_task_hooks(task)
    episodes: list[Episode] = []
    env_id: str | None = None
    env_kwargs: dict[str, Any] = {}
    expected_dims: tuple[int, int] | None = None
    remaining = max_episodes

    for ds_idx, dataset_id in enumerate(dataset_ids):
        if remaining is not None and remaining <= 0:
            break

        dataset = minari.load_dataset(dataset_id, download=download)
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
                )
            )
            loaded_here += 1

        if remaining is not None:
            remaining -= loaded_here

    if not episodes or env_id is None:
        raise ValueError(
            f"No valid episodes (len >= {min_episode_length}) loaded from datasets: {list(dataset_ids)}."
        )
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

        states_parts: list[Float32Array] = []
        actions_parts: list[Float32Array] = []
        rewards_parts: list[Float32Array] = []
        mc_parts: list[Float32Array] = []
        aux_parts: list[Float32Array] = []
        ep_descs: list[Float32Array] = []
        valid_starts: list[np.ndarray] = []
        valid_ep_ids: list[np.ndarray] = []

        offset = 0
        for ep_idx, ep in enumerate(eligible):
            t_len = len(ep)
            states_plus = np.concatenate([ep.states, ep.next_states[-1:]], axis=0)
            tail_rem = float(ep.mc_returns[-1] - ep.rewards[-1])
            tail_val = np.float32(tail_rem / gamma) if abs(tail_rem) > 1e-5 else np.float32(0.0)
            mc_plus = np.append(ep.mc_returns, tail_val).astype(np.float32)

            act_pad = np.vstack([ep.actions, np.zeros((1, ep.actions.shape[1]), dtype=np.float32)])
            rew_pad = np.append(ep.rewards, np.float32(0.0)).astype(np.float32)
            aux_pad = np.vstack([ep.aux_targets, np.zeros((1, ep.aux_targets.shape[1]), dtype=np.float32)])

            states_parts.append(states_plus)
            actions_parts.append(act_pad)
            rewards_parts.append(rew_pad)
            mc_parts.append(mc_plus)
            aux_parts.append(aux_pad)
            ep_descs.append(ep.descriptor)

            n_starts = t_len - horizon + 1
            valid_starts.append(np.arange(offset, offset + n_starts, dtype=np.int64))
            valid_ep_ids.append(np.full(n_starts, ep_idx, dtype=np.int64))
            offset += t_len + 1

        self.states = torch.as_tensor(np.concatenate(states_parts, axis=0), dtype=torch.float32, device=device)
        self.actions = torch.as_tensor(np.concatenate(actions_parts, axis=0), dtype=torch.float32, device=device)
        self.rewards = torch.as_tensor(np.concatenate(rewards_parts, axis=0), dtype=torch.float32, device=device)
        self.mc_returns = torch.as_tensor(np.concatenate(mc_parts, axis=0), dtype=torch.float32, device=device)
        self.aux_targets = torch.as_tensor(np.concatenate(aux_parts, axis=0), dtype=torch.float32, device=device)
        self.ep_descriptors = torch.as_tensor(np.stack(ep_descs, axis=0), dtype=torch.float32, device=device)
        self.valid_starts = torch.as_tensor(np.concatenate(valid_starts, axis=0), dtype=torch.long, device=device)
        self.valid_ep_ids = torch.as_tensor(np.concatenate(valid_ep_ids, axis=0), dtype=torch.long, device=device)
        self._h_offsets = torch.arange(horizon, dtype=torch.long, device=device)
        self._hp1_offsets = torch.arange(horizon + 1, dtype=torch.long, device=device)

    def sample(self, batch_size: int) -> dict[str, Tensor]:
        pick = torch.randint(0, self.valid_starts.shape[0], (batch_size,), generator=self._gen, device=self.device)
        starts = self.valid_starts[pick]
        idx_h = starts.unsqueeze(1) + self._h_offsets.unsqueeze(0)
        idx_hp1 = starts.unsqueeze(1) + self._hp1_offsets.unsqueeze(0)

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
