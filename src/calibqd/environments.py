"""MuJoCo physics perturbation wrappers and real-environment rollout evaluation.

Gymnasium and gymnasium-robotics are imported lazily inside environment factory
functions so core ``calibqd`` modules stay independent of MuJoCo.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

_DICT_OBS_KEY_ORDER: tuple[str, ...] = ("observation", "achieved_goal", "desired_goal")
_ROBOTICS_REGISTERED = False


@dataclass(frozen=True)
class DynamicsPerturbation:
    """Multiplicative physics shift applied to a MuJoCo evaluation environment."""

    name: str
    mass_scale: float = 1.0
    friction_scale: float = 1.0
    actuator_gain: float = 1.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("perturbation name must be non-empty.")
        if (
            not math.isfinite(self.mass_scale)
            or self.mass_scale <= 0.0
            or not math.isfinite(self.friction_scale)
            or self.friction_scale <= 0.0
            or not math.isfinite(self.actuator_gain)
            or self.actuator_gain <= 0.0
        ):
            raise ValueError(
                "mass_scale, friction_scale, and actuator_gain must all be finite and > 0."
            )


STANDARD_PERTURBATIONS: tuple[DynamicsPerturbation, ...] = (
    DynamicsPerturbation(name="nominal", mass_scale=1.0, friction_scale=1.0, actuator_gain=1.0),
    DynamicsPerturbation(name="mass_0.5x", mass_scale=0.5, friction_scale=1.0, actuator_gain=1.0),
    DynamicsPerturbation(name="mass_1.5x", mass_scale=1.5, friction_scale=1.0, actuator_gain=1.0),
    DynamicsPerturbation(name="mass_2.0x", mass_scale=2.0, friction_scale=1.0, actuator_gain=1.0),
    DynamicsPerturbation(name="actuator_0.7x", mass_scale=1.0, friction_scale=1.0, actuator_gain=0.7),
    DynamicsPerturbation(name="friction_0.5x", mass_scale=1.0, friction_scale=0.5, actuator_gain=1.0),
)


def flatten_observation(obs: Any) -> NDArray[np.float32]:
    """Flatten a dict or vector observation identically to ``datasets.load_minari_episodes``."""
    if isinstance(obs, Mapping):
        ordered = [k for k in _DICT_OBS_KEY_ORDER if k in obs]
        extras = sorted(k for k in obs if k not in _DICT_OBS_KEY_ORDER)
        keys = ordered + extras
        if not keys:
            raise ValueError("Observation dict must contain at least one key.")
        parts = [np.asarray(obs[k], dtype=np.float32).reshape(-1) for k in keys]
        return np.concatenate(parts, axis=0).astype(np.float32, copy=False)
    return np.asarray(obs, dtype=np.float32).reshape(-1)


def _locate_mujoco_handles(env: Any) -> tuple[Any | None, Any | None]:
    unwrapped = getattr(env, "unwrapped", env)
    model = getattr(unwrapped, "model", None)
    if model is not None:
        return model, getattr(unwrapped, "data", None)
    return None, None


def _sync_mujoco_constants(model: Any, data: Any | None) -> None:
    if data is None:
        return
    import mujoco  # Lazy import keeps core calibqd independent of mujoco.

    mujoco.mj_setConst(model, data)


def apply_mujoco_perturbation(
    env: Any,
    perturbation: DynamicsPerturbation,
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """Scale MuJoCo mass, uniform-density inertia, and friction in place; return originals."""
    model, data = _locate_mujoco_handles(env)
    if model is None:
        if perturbation.mass_scale != 1.0 or perturbation.friction_scale != 1.0:
            raise AttributeError(
                f"Cannot apply mass/friction perturbation {perturbation.name!r}: "
                "environment exposes no MuJoCo model."
            )
        return None, None, None

    orig_mass = np.array(model.body_mass, copy=True)
    orig_friction = np.array(model.geom_friction, copy=True)
    orig_inertia = (
        np.array(model.body_inertia, copy=True) if hasattr(model, "body_inertia") else None
    )

    if perturbation.mass_scale != 1.0:
        model.body_mass[:] = orig_mass * perturbation.mass_scale
        if orig_inertia is not None:
            # Uniform-density scaling keeps rotational inertia physically consistent with mass.
            model.body_inertia[:] = orig_inertia * perturbation.mass_scale
        _sync_mujoco_constants(model, data)

    if perturbation.friction_scale != 1.0:
        model.geom_friction[:] = orig_friction * perturbation.friction_scale

    return orig_mass, orig_friction, orig_inertia


class PerturbedMuJoCoWrapper:
    """Wrapper applying mass/inertia/friction scaling on init, actuator gain in step, and restore on close."""

    def __init__(self, env: Any, perturbation: DynamicsPerturbation) -> None:
        self.env = env
        self.perturbation = perturbation
        self.action_space = env.action_space
        self.observation_space = env.observation_space
        self._orig_mass, self._orig_friction, self._orig_inertia = apply_mujoco_perturbation(
            env, perturbation
        )
        self._restored = False

    @property
    def unwrapped(self) -> Any:
        return getattr(self.env, "unwrapped", self.env)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        if options is None:
            return self.env.reset(seed=seed)
        return self.env.reset(seed=seed, options=options)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        arr = np.asarray(action, dtype=np.float32)
        low = getattr(self.action_space, "low", None)
        high = getattr(self.action_space, "high", None)
        if low is not None and high is not None:
            # Clip before actuator_gain so policies cannot bypass actuator degradation via saturation.
            arr = np.clip(arr, low, high)
        arr = arr * float(self.perturbation.actuator_gain)
        if low is not None and high is not None:
            arr = np.clip(arr, low, high)
        space_dtype = getattr(self.action_space, "dtype", None)
        if space_dtype is not None:
            arr = arr.astype(space_dtype, copy=False)
        return self.env.step(arr)

    def close(self) -> None:
        if not self._restored:
            model, data = _locate_mujoco_handles(self.env)
            if model is not None:
                mass_changed = self._orig_mass is not None and self.perturbation.mass_scale != 1.0
                if self._orig_mass is not None:
                    model.body_mass[:] = self._orig_mass
                if self._orig_inertia is not None and hasattr(model, "body_inertia"):
                    model.body_inertia[:] = self._orig_inertia
                if self._orig_friction is not None:
                    model.geom_friction[:] = self._orig_friction
                if mass_changed:
                    _sync_mujoco_constants(model, data)
            self._restored = True
        self.env.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def __enter__(self) -> PerturbedMuJoCoWrapper:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _ensure_robotics_registered(gym: Any) -> None:
    global _ROBOTICS_REGISTERED
    if _ROBOTICS_REGISTERED:
        return
    try:
        import gymnasium_robotics
    except ImportError:
        return
    gym.register_envs(gymnasium_robotics)
    _ROBOTICS_REGISTERED = True


def make_perturbed_env(
    env_id: str,
    perturbation: DynamicsPerturbation,
    seed: int | None = None,
    env_kwargs: Mapping[str, Any] | None = None,
) -> PerturbedMuJoCoWrapper:
    """Create a Gymnasium environment wrapped with ``PerturbedMuJoCoWrapper``."""
    import gymnasium as gym  # Lazy import keeps core calibqd independent of gymnasium/mujoco.

    _ensure_robotics_registered(gym)
    env = gym.make(env_id, **dict(env_kwargs or {}))
    wrapped = PerturbedMuJoCoWrapper(env, perturbation)
    if seed is not None:
        wrapped.reset(seed=seed)
        if hasattr(wrapped.action_space, "seed"):
            wrapped.action_space.seed(seed)
    return wrapped


@dataclass(frozen=True)
class RolloutSummary:
    """Aggregate real-environment evaluation metrics for one perturbation condition."""

    perturbation: str
    episode_returns: tuple[float, ...]
    mean_return: float
    std_return: float
    mean_step_ms: float
    mode_counts: dict[str, int]
    s2_rate: float
    niche_switch_rate: float
    discounted_returns: tuple[float, ...] = ()
    mean_discounted_return: float = 0.0
    initial_states: tuple[NDArray[np.float32], ...] = ()
    adapted_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize rollout metrics for JSON output, omitting raw initial_states arrays."""
        raw = asdict(self)
        raw.pop("initial_states", None)
        return raw


def _extract_mode(info: Any) -> str:
    if isinstance(info, Mapping):
        return str(info.get("mode", "unknown"))
    return str(getattr(info, "mode", "unknown"))


def _extract_residual_adapted(info: Any) -> bool:
    if isinstance(info, Mapping):
        return bool(info.get("residual_adapted", False))
    return bool(getattr(info, "residual_adapted", False))


def evaluate_agent_in_env(
    env_id: str,
    agent: Any,
    perturbation: DynamicsPerturbation,
    num_episodes: int,
    max_steps: int,
    seed: int,
    device: torch.device,
    gamma: float = 0.99,
    env_kwargs: Mapping[str, Any] | None = None,
) -> RolloutSummary:
    """Run real perturbed MuJoCo rollouts and collect return, discounted return, latency, and routing stats."""
    if num_episodes < 1:
        raise ValueError(f"num_episodes must be >= 1; got {num_episodes}.")
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1; got {max_steps}.")
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must lie in (0, 1]; got {gamma}.")

    env = make_perturbed_env(env_id, perturbation, env_kwargs=env_kwargs)
    episode_returns: list[float] = []
    discounted_returns: list[float] = []
    initial_states: list[NDArray[np.float32]] = []
    mode_counts: dict[str, int] = {}
    total_steps = 0
    total_act_ms = 0.0
    s2_steps = 0
    s2_adapted_steps = 0
    niche_switch_steps = 0
    has_observe = callable(getattr(agent, "observe_transition", None))
    is_cuda = device.type == "cuda"

    try:
        for ep_idx in range(num_episodes):
            ep_seed = seed + ep_idx
            # Re-seed per episode so stochastic planners (e.g. MPPI) share paired RNG across agents.
            torch.manual_seed(ep_seed)
            if is_cuda:
                torch.cuda.manual_seed_all(ep_seed)

            obs_raw, _ = env.reset(seed=ep_seed)
            obs_np = flatten_observation(obs_raw)
            initial_states.append(obs_np.copy())
            agent.reset_episode()
            ep_return = 0.0
            ep_disc_return = 0.0
            discount = 1.0

            for _ in range(max_steps):
                obs_tensor = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
                if is_cuda:
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                action_out, info = agent.act(obs_tensor)
                if is_cuda:
                    torch.cuda.synchronize(device)
                total_act_ms += (time.perf_counter() - t0) * 1000.0

                if isinstance(action_out, Tensor):
                    action_tensor = action_out.detach().to(device=device, dtype=torch.float32).reshape(-1)
                    action_np = action_tensor.cpu().numpy()
                else:
                    action_np = np.asarray(action_out, dtype=np.float32).reshape(-1)
                    action_tensor = torch.as_tensor(action_np, dtype=torch.float32, device=device)

                next_obs_raw, reward, terminated, truncated, _ = env.step(action_np)
                next_obs_np = flatten_observation(next_obs_raw)
                reward_f = float(reward)

                if has_observe:
                    next_obs_tensor = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
                    agent.observe_transition(obs_tensor, action_tensor, reward_f, next_obs_tensor)

                ep_return += reward_f
                ep_disc_return += discount * reward_f
                discount *= gamma
                total_steps += 1
                mode = _extract_mode(info)
                mode_counts[mode] = mode_counts.get(mode, 0) + 1
                mode_lower = mode.lower()
                if mode_lower.startswith("system2") or "mppi" in mode_lower or "mpc" in mode_lower:
                    s2_steps += 1
                    if _extract_residual_adapted(info):
                        s2_adapted_steps += 1
                if mode_lower == "niche_switch" or "switch" in mode_lower:
                    niche_switch_steps += 1

                obs_np = next_obs_np
                if terminated or truncated:
                    break

            episode_returns.append(ep_return)
            discounted_returns.append(ep_disc_return)
    finally:
        env.close()

    returns_arr = np.asarray(episode_returns, dtype=np.float64)
    disc_arr = np.asarray(discounted_returns, dtype=np.float64)
    denom = float(max(total_steps, 1))
    return RolloutSummary(
        perturbation=perturbation.name,
        episode_returns=tuple(float(v) for v in episode_returns),
        mean_return=float(np.mean(returns_arr)),
        std_return=float(np.std(returns_arr, ddof=0)),
        mean_step_ms=total_act_ms / denom,
        mode_counts=mode_counts,
        s2_rate=s2_steps / denom,
        niche_switch_rate=niche_switch_steps / denom,
        discounted_returns=tuple(float(v) for v in discounted_returns),
        mean_discounted_return=float(np.mean(disc_arr)),
        initial_states=tuple(initial_states),
        adapted_rate=(s2_adapted_steps / float(s2_steps)) if s2_steps > 0 else 0.0,
    )
