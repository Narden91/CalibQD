"""MuJoCo physics perturbation wrappers and real-environment rollout evaluation.

Gymnasium and gymnasium-robotics are imported lazily inside environment factory
functions so core ``calibqd`` modules stay independent of MuJoCo.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

_DICT_OBS_KEY_ORDER: tuple[str, ...] = ("observation", "achieved_goal", "desired_goal")
_ROBOTICS_REGISTERED = False


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


@dataclass(frozen=True)
class DynamicsPerturbation:
    """Multiplicative physics shift applied to a MuJoCo evaluation environment."""

    name: str
    mass_scale: float = 1.0
    friction_scale: float = 1.0
    actuator_gain: float | tuple[float, ...] = 1.0
    fault_onset_step: int = 0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("perturbation name must be non-empty.")
        if (
            not _is_real_number(self.mass_scale)
            or not math.isfinite(float(self.mass_scale))
            or float(self.mass_scale) <= 0.0
            or not _is_real_number(self.friction_scale)
            or not math.isfinite(float(self.friction_scale))
            or float(self.friction_scale) <= 0.0
        ):
            raise ValueError("mass_scale and friction_scale must both be finite and > 0.")

        object.__setattr__(self, "mass_scale", float(self.mass_scale))
        object.__setattr__(self, "friction_scale", float(self.friction_scale))

        gain = self.actuator_gain
        if _is_real_number(gain):
            gain_f = float(gain)
            if not math.isfinite(gain_f) or gain_f < 0.0:
                raise ValueError("Scalar actuator_gain must be finite and >= 0.")
            object.__setattr__(self, "actuator_gain", gain_f)
        elif isinstance(gain, (tuple, list, np.ndarray)):
            if isinstance(gain, np.ndarray) and gain.ndim != 1:
                raise ValueError(f"actuator_gain array must be 1D; got shape {gain.shape}.")
            seq = list(gain)
            if not seq:
                raise ValueError("actuator_gain sequence must be non-empty.")
            validated: list[float] = []
            for elem in seq:
                if not _is_real_number(elem):
                    raise ValueError(f"actuator_gain elements must be real numbers; got {elem!r}.")
                elem_f = float(elem)
                if not math.isfinite(elem_f) or elem_f < 0.0:
                    raise ValueError("All actuator_gain elements must be finite and >= 0.")
                validated.append(elem_f)
            object.__setattr__(self, "actuator_gain", tuple(validated))
        else:
            raise ValueError(
                "actuator_gain must be a finite scalar >= 0 or a non-empty 1D sequence of values >= 0."
            )

        if (
            not isinstance(self.fault_onset_step, int)
            or isinstance(self.fault_onset_step, bool)
            or self.fault_onset_step < 0
        ):
            raise ValueError("fault_onset_step must be an integer >= 0.")


STANDARD_PERTURBATIONS: tuple[DynamicsPerturbation, ...] = (
    DynamicsPerturbation(name="nominal", mass_scale=1.0, friction_scale=1.0, actuator_gain=1.0),
    DynamicsPerturbation(name="mass_0.5x", mass_scale=0.5, friction_scale=1.0, actuator_gain=1.0),
    DynamicsPerturbation(name="mass_1.5x", mass_scale=1.5, friction_scale=1.0, actuator_gain=1.0),
    DynamicsPerturbation(name="mass_2.0x", mass_scale=2.0, friction_scale=1.0, actuator_gain=1.0),
    DynamicsPerturbation(name="actuator_0.7x", mass_scale=1.0, friction_scale=1.0, actuator_gain=0.7),
    DynamicsPerturbation(name="friction_0.5x", mass_scale=1.0, friction_scale=0.5, actuator_gain=1.0),
)

MODERATE_PERTURBATIONS: tuple[DynamicsPerturbation, ...] = (
    DynamicsPerturbation(name="mass_0.75x", mass_scale=0.75, friction_scale=1.0, actuator_gain=1.0),
    DynamicsPerturbation(name="mass_1.25x", mass_scale=1.25, friction_scale=1.0, actuator_gain=1.0),
    DynamicsPerturbation(name="actuator_0.80x", mass_scale=1.0, friction_scale=1.0, actuator_gain=0.8),
    DynamicsPerturbation(name="friction_0.70x", mass_scale=1.0, friction_scale=0.7, actuator_gain=1.0),
)

FAULT_PERTURBATIONS_BY_TASK: Mapping[str, tuple[DynamicsPerturbation, ...]] = {
    "walker2d": (
        DynamicsPerturbation(
            name="right_leg_weak_0.2x",
            actuator_gain=(0.2, 0.2, 0.2, 1.0, 1.0, 1.0),
        ),
        DynamicsPerturbation(
            name="knee_locked_0.0x",
            actuator_gain=(1.0, 0.0, 1.0, 1.0, 1.0, 1.0),
        ),
        DynamicsPerturbation(
            name="sudden_mass_2.0x_t150",
            mass_scale=2.0,
            fault_onset_step=150,
        ),
        DynamicsPerturbation(
            name="sudden_right_leg_weak_t150",
            actuator_gain=(0.2, 0.2, 0.2, 1.0, 1.0, 1.0),
            fault_onset_step=150,
        ),
    ),
    "hopper": (
        DynamicsPerturbation(
            name="foot_weak_0.2x",
            actuator_gain=(1.0, 1.0, 0.2),
        ),
        DynamicsPerturbation(
            name="leg_locked_0.0x",
            actuator_gain=(1.0, 0.0, 1.0),
        ),
        DynamicsPerturbation(
            name="sudden_mass_2.0x_t150",
            mass_scale=2.0,
            fault_onset_step=150,
        ),
        DynamicsPerturbation(
            name="sudden_foot_weak_t150",
            actuator_gain=(1.0, 1.0, 0.2),
            fault_onset_step=150,
        ),
    ),
    "halfcheetah": (
        DynamicsPerturbation(
            name="front_leg_weak_0.2x",
            actuator_gain=(1.0, 1.0, 1.0, 0.2, 0.2, 0.2),
        ),
        DynamicsPerturbation(
            name="sudden_mass_2.0x_t150",
            mass_scale=2.0,
            fault_onset_step=150,
        ),
    ),
    "pen": (
        DynamicsPerturbation(
            name="sudden_mass_2.0x_t40",
            mass_scale=2.0,
            fault_onset_step=40,
        ),
        DynamicsPerturbation(
            name="sudden_friction_0.5x_t40",
            friction_scale=0.5,
            fault_onset_step=40,
        ),
    ),
    "ant": (
        # Verified MuJoCo Ant-v5 actuators: (2,3) = front-left leg 1 (hip_1, ankle_1).
        DynamicsPerturbation(
            name="leg1_weak_0.2x",
            actuator_gain=(1.0, 1.0, 0.2, 0.2, 1.0, 1.0, 1.0, 1.0),
        ),
        DynamicsPerturbation(
            name="leg1_locked_0.0x",
            actuator_gain=(1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0),
        ),
        DynamicsPerturbation(
            name="sudden_leg1_locked_t150",
            actuator_gain=(1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0),
            fault_onset_step=150,
        ),
        DynamicsPerturbation(
            name="sudden_mass_1.5x_t150",
            mass_scale=1.5,
            fault_onset_step=150,
        ),
    ),
}


def get_task_perturbations(task: str, suite: str = "all") -> tuple[DynamicsPerturbation, ...]:
    """Return perturbation presets for ``task`` under suite in {'standard', 'moderate', 'faults', 'all', 'full'}."""
    task_key = task.strip().lower()
    if task_key not in FAULT_PERTURBATIONS_BY_TASK:
        raise ValueError(
            f"Unsupported task {task!r}. Expected one of {tuple(FAULT_PERTURBATIONS_BY_TASK)}."
        )
    suite_key = suite.strip().lower()
    if suite_key == "standard":
        return STANDARD_PERTURBATIONS
    if suite_key == "moderate":
        return (STANDARD_PERTURBATIONS[0], *MODERATE_PERTURBATIONS)
    if suite_key == "faults":
        return FAULT_PERTURBATIONS_BY_TASK[task_key]
    if suite_key == "all":
        return STANDARD_PERTURBATIONS + FAULT_PERTURBATIONS_BY_TASK[task_key]
    if suite_key == "full":
        return STANDARD_PERTURBATIONS + MODERATE_PERTURBATIONS + FAULT_PERTURBATIONS_BY_TASK[task_key]
    raise ValueError(
        f"Unsupported perturbation suite {suite!r}. Expected 'standard', 'moderate', 'faults', 'all', or 'full'."
    )


@dataclass(frozen=True)
class BehaviorConstraint:
    """Test-time physical behavioral or action-budget constraint (Suite A)."""

    name: str
    task: str
    max_desc: tuple[float, ...]
    onset_step: int = 0
    window_horizon: int = 25

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("constraint name must be non-empty.")
        if not self.max_desc or any(math.isnan(float(v)) for v in self.max_desc):
            raise ValueError("max_desc must be non-empty with no NaN entries.")
        if not any(math.isfinite(float(v)) for v in self.max_desc):
            raise ValueError("max_desc must contain at least one finite cap.")
        if isinstance(self.onset_step, bool) or self.onset_step < 0:
            raise ValueError("onset_step must be an integer >= 0.")
        if isinstance(self.window_horizon, bool) or self.window_horizon < 1:
            raise ValueError("window_horizon must be an integer >= 1.")

    def descriptor_upper_caps(self) -> tuple[float, ...]:
        """Convert physical upper caps into exact monotone [0, 1] descriptor-space caps."""
        from calibqd.datasets import physical_to_descriptor_cap

        return tuple(
            physical_to_descriptor_cap(self.task, idx, float(val)) if math.isfinite(float(val)) else math.inf
            for idx, val in enumerate(self.max_desc)
        )


CONSTRAINTS_BY_TASK: Mapping[str, tuple[BehaviorConstraint, ...]] = {
    "walker2d": (
        BehaviorConstraint("speed_cap_3.5", "walker2d", (3.5, math.inf), onset_step=0),
        BehaviorConstraint("sudden_speed_cap_3.5_t150", "walker2d", (3.5, math.inf), onset_step=150),
        BehaviorConstraint("torque_cap_0.60", "walker2d", (math.inf, 0.60), onset_step=0),
        BehaviorConstraint("sudden_torque_cap_0.60_t150", "walker2d", (math.inf, 0.60), onset_step=150),
        BehaviorConstraint("joint_cap_v4.0_u0.62", "walker2d", (4.0, 0.62), onset_step=0),
    ),
    "hopper": (
        BehaviorConstraint("speed_cap_2.4", "hopper", (2.4, math.inf), onset_step=0),
        BehaviorConstraint("sudden_speed_cap_2.4_t150", "hopper", (2.4, math.inf), onset_step=150),
        BehaviorConstraint("torque_cap_0.55", "hopper", (math.inf, 0.55), onset_step=0),
        BehaviorConstraint("sudden_torque_cap_0.55_t150", "hopper", (math.inf, 0.55), onset_step=150),
        BehaviorConstraint("joint_cap_v2.6_u0.58", "hopper", (2.6, 0.58), onset_step=0),
    ),
    "halfcheetah": (
        BehaviorConstraint("speed_cap_9.0", "halfcheetah", (9.0, math.inf), onset_step=0),
        BehaviorConstraint("sudden_speed_cap_9.0_t150", "halfcheetah", (9.0, math.inf), onset_step=150),
        BehaviorConstraint("torque_cap_0.65", "halfcheetah", (math.inf, 0.65), onset_step=0),
        BehaviorConstraint("sudden_torque_cap_0.65_t150", "halfcheetah", (math.inf, 0.65), onset_step=150),
        BehaviorConstraint("joint_cap_v10.5_u0.70", "halfcheetah", (10.5, 0.70), onset_step=0),
    ),
    "pen": (
        BehaviorConstraint("pen_speed_cap_2.0", "pen", (2.0, math.inf), onset_step=0),
        BehaviorConstraint("sudden_pen_speed_cap_2.0_t40", "pen", (2.0, math.inf), onset_step=40),
        BehaviorConstraint("effort_cap_0.78", "pen", (math.inf, 0.78), onset_step=0),
        BehaviorConstraint("sudden_effort_cap_0.78_t40", "pen", (math.inf, 0.78), onset_step=40),
    ),
    "ant": (
        # Verified live Ant-v5 qpos0: dim 0 = true +x front share (acts 0..3), dim 1 = true +y left share (acts 2..5).
        BehaviorConstraint("front_share_cap_0.45", "ant", (0.45, math.inf), onset_step=0),
        BehaviorConstraint("sudden_front_share_cap_0.45_t150", "ant", (0.45, math.inf), onset_step=150),
        BehaviorConstraint("left_share_cap_0.45", "ant", (math.inf, 0.45), onset_step=0),
        BehaviorConstraint("sudden_left_share_cap_0.45_t150", "ant", (math.inf, 0.45), onset_step=150),
    ),
}


def get_task_constraints(task: str) -> tuple[BehaviorConstraint, ...]:
    """Return Suite A test-time physical constraints (persistent + sudden onset) for ``task``."""
    task_key = task.strip().lower()
    if task_key not in CONSTRAINTS_BY_TASK:
        raise ValueError(
            f"Unsupported task {task!r}. Expected one of {tuple(CONSTRAINTS_BY_TASK)}."
        )
    return CONSTRAINTS_BY_TASK[task_key]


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

    # mj_setConst overwrites data.qpos with model.qpos0; sync model constants on a
    # scratch MjData and refresh live kinematics/mass matrices with mj_forward.
    scratch = mujoco.MjData(model)
    mujoco.mj_setConst(model, scratch)
    mujoco.mj_forward(model, data)


def _capture_mujoco_constants(
    env: Any,
    perturbation: DynamicsPerturbation,
) -> tuple[
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
]:
    model, _ = _locate_mujoco_handles(env)
    if model is None:
        if perturbation.mass_scale != 1.0 or perturbation.friction_scale != 1.0:
            raise AttributeError(
                f"Cannot apply mass/friction perturbation {perturbation.name!r}: "
                "environment exposes no MuJoCo model."
            )
        return None, None, None, None, None

    orig_mass = np.array(model.body_mass, copy=True)
    orig_friction = np.array(model.geom_friction, copy=True)
    orig_inertia = (
        np.array(model.body_inertia, copy=True) if hasattr(model, "body_inertia") else None
    )
    orig_gainprm = (
        np.array(model.actuator_gainprm, copy=True) if hasattr(model, "actuator_gainprm") else None
    )
    orig_biasprm = (
        np.array(model.actuator_biasprm, copy=True) if hasattr(model, "actuator_biasprm") else None
    )
    return orig_mass, orig_friction, orig_inertia, orig_gainprm, orig_biasprm


def _servo_actuator_mask(env: Any, action_dim: int) -> NDArray[np.bool_] | None:
    """Return boolean mask of MuJoCo affine position-servo actuators (biastype == 1), if any."""
    model, _ = _locate_mujoco_handles(env)
    if model is None or not hasattr(model, "actuator_biastype"):
        return None
    biastype = np.asarray(model.actuator_biastype)
    if biastype.ndim != 1 or biastype.shape[0] != action_dim:
        return None
    mask = biastype == 1
    return mask if bool(np.any(mask)) else None


def _apply_perturbation_from_orig(
    env: Any,
    perturbation: DynamicsPerturbation,
    orig_mass: NDArray[np.float64] | None,
    orig_friction: NDArray[np.float64] | None,
    orig_inertia: NDArray[np.float64] | None,
    orig_gainprm: NDArray[np.float64] | None = None,
    orig_biasprm: NDArray[np.float64] | None = None,
    servo_mask: NDArray[np.bool_] | None = None,
    actuator_gain: float | NDArray[np.float32] = 1.0,
) -> bool:
    has_servo_scale = servo_mask is not None and not (
        isinstance(actuator_gain, float) and actuator_gain == 1.0
    )
    if perturbation.mass_scale == 1.0 and perturbation.friction_scale == 1.0 and not has_servo_scale:
        return False
    model, data = _locate_mujoco_handles(env)
    if model is None:
        raise AttributeError(
            f"Cannot apply mass/friction perturbation {perturbation.name!r}: "
            "environment exposes no MuJoCo model."
        )
    modified = False
    if perturbation.mass_scale != 1.0 and orig_mass is not None:
        model.body_mass[:] = orig_mass * perturbation.mass_scale
        if orig_inertia is not None and hasattr(model, "body_inertia"):
            # Uniform-density scaling keeps rotational inertia physically consistent with mass.
            model.body_inertia[:] = orig_inertia * perturbation.mass_scale
        _sync_mujoco_constants(model, data)
        modified = True
    if perturbation.friction_scale != 1.0 and orig_friction is not None:
        model.geom_friction[:] = orig_friction * perturbation.friction_scale
        modified = True
    if has_servo_scale and servo_mask is not None and orig_gainprm is not None and orig_biasprm is not None:
        # Scale affine position-servo stiffness kp (gainprm[:, 0] and biasprm[:, 1]) jointly so
        # rest-angle equilibrium q_target = ctrl stays intact while grip/servo stiffness drops.
        gain_vec = (
            np.full(servo_mask.shape[0], float(actuator_gain), dtype=np.float64)
            if isinstance(actuator_gain, float)
            else np.asarray(actuator_gain, dtype=np.float64)
        )
        model.actuator_gainprm[servo_mask, 0] = orig_gainprm[servo_mask, 0] * gain_vec[servo_mask]
        model.actuator_biasprm[servo_mask, 1] = orig_biasprm[servo_mask, 1] * gain_vec[servo_mask]
        modified = True
    return modified


def _restore_nominal_from_orig(
    env: Any,
    perturbation: DynamicsPerturbation,
    orig_mass: NDArray[np.float64] | None,
    orig_friction: NDArray[np.float64] | None,
    orig_inertia: NDArray[np.float64] | None,
    orig_gainprm: NDArray[np.float64] | None = None,
    orig_biasprm: NDArray[np.float64] | None = None,
) -> None:
    model, data = _locate_mujoco_handles(env)
    if model is None:
        return
    mass_changed = orig_mass is not None and perturbation.mass_scale != 1.0
    if orig_mass is not None:
        model.body_mass[:] = orig_mass
    if orig_inertia is not None and hasattr(model, "body_inertia"):
        model.body_inertia[:] = orig_inertia
    if orig_friction is not None:
        model.geom_friction[:] = orig_friction
    if orig_gainprm is not None and hasattr(model, "actuator_gainprm"):
        model.actuator_gainprm[:] = orig_gainprm
    if orig_biasprm is not None and hasattr(model, "actuator_biasprm"):
        model.actuator_biasprm[:] = orig_biasprm
    if mass_changed:
        _sync_mujoco_constants(model, data)


def apply_mujoco_perturbation(
    env: Any,
    perturbation: DynamicsPerturbation,
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """Scale MuJoCo mass, uniform-density inertia, and friction in place; return originals."""
    orig_mass, orig_friction, orig_inertia, orig_gainprm, orig_biasprm = _capture_mujoco_constants(
        env, perturbation
    )
    action_shape = getattr(getattr(env, "action_space", None), "shape", None)
    servo_mask = (
        _servo_actuator_mask(env, int(action_shape[0]))
        if action_shape is not None and len(action_shape) == 1
        else None
    )
    act_gain: float | NDArray[np.float32] = (
        np.asarray(perturbation.actuator_gain, dtype=np.float32)
        if isinstance(perturbation.actuator_gain, tuple)
        else float(perturbation.actuator_gain)
    )
    _apply_perturbation_from_orig(
        env,
        perturbation,
        orig_mass,
        orig_friction,
        orig_inertia,
        orig_gainprm=orig_gainprm,
        orig_biasprm=orig_biasprm,
        servo_mask=servo_mask,
        actuator_gain=act_gain,
    )
    return orig_mass, orig_friction, orig_inertia


class PerturbedMuJoCoWrapper:
    """Wrapper applying mass/inertia/friction scaling and actuator gain (with optional onset step)."""

    def __init__(self, env: Any, perturbation: DynamicsPerturbation) -> None:
        self.env = env
        self.perturbation = perturbation
        self.action_space = env.action_space
        self.observation_space = env.observation_space

        if isinstance(perturbation.actuator_gain, tuple):
            action_shape = getattr(self.action_space, "shape", None)
            if (
                action_shape is None
                or len(action_shape) != 1
                or int(action_shape[0]) != len(perturbation.actuator_gain)
            ):
                raise ValueError(
                    f"actuator_gain length ({len(perturbation.actuator_gain)}) does not match "
                    f"env.action_space.shape {action_shape}."
                )
            self._actuator_gain: float | NDArray[np.float32] = np.asarray(
                perturbation.actuator_gain, dtype=np.float32
            )
        else:
            self._actuator_gain = float(perturbation.actuator_gain)

        (
            self._orig_mass,
            self._orig_friction,
            self._orig_inertia,
            self._orig_gainprm,
            self._orig_biasprm,
        ) = _capture_mujoco_constants(env, perturbation)
        action_shape = getattr(self.action_space, "shape", None)
        self._servo_mask = (
            _servo_actuator_mask(env, int(action_shape[0]))
            if action_shape is not None and len(action_shape) == 1
            else None
        )
        self._act_low = getattr(self.action_space, "low", None)
        self._act_high = getattr(self.action_space, "high", None)
        self._act_dtype = getattr(self.action_space, "dtype", None)
        self._has_actuator_gain = not (
            isinstance(self._actuator_gain, float) and self._actuator_gain == 1.0
        )
        # Position-servo actuators scale stiffness kp via gainprm/biasprm; only non-servo
        # torque actuators scale the command vector arr directly.
        if not self._has_actuator_gain or self._servo_mask is None:
            self._action_scale_arr: float | NDArray[np.float32] | None = (
                self._actuator_gain if self._has_actuator_gain else None
            )
        elif bool(np.all(self._servo_mask)):
            self._action_scale_arr = None
        else:
            vec = (
                np.full(self._servo_mask.shape[0], float(self._actuator_gain), dtype=np.float32)
                if isinstance(self._actuator_gain, float)
                else self._actuator_gain.copy()
            )
            vec[self._servo_mask] = 1.0
            self._action_scale_arr = vec
        self._step_count: int = 0
        self._fault_active: bool = perturbation.fault_onset_step == 0
        self._physics_modified: bool = False
        if self._fault_active:
            self._physics_modified = _apply_perturbation_from_orig(
                self.env,
                self.perturbation,
                self._orig_mass,
                self._orig_friction,
                self._orig_inertia,
                orig_gainprm=self._orig_gainprm,
                orig_biasprm=self._orig_biasprm,
                servo_mask=self._servo_mask,
                actuator_gain=self._actuator_gain,
            )
        self._closed = False

    @property
    def unwrapped(self) -> Any:
        return getattr(self.env, "unwrapped", self.env)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        if self.perturbation.fault_onset_step == 0:
            self._step_count = 0
            self._fault_active = True
            if not self._physics_modified:
                self._physics_modified = _apply_perturbation_from_orig(
                    self.env,
                    self.perturbation,
                    self._orig_mass,
                    self._orig_friction,
                    self._orig_inertia,
                    orig_gainprm=self._orig_gainprm,
                    orig_biasprm=self._orig_biasprm,
                    servo_mask=self._servo_mask,
                    actuator_gain=self._actuator_gain,
                )
        else:
            if self._physics_modified:
                _restore_nominal_from_orig(
                    self.env,
                    self.perturbation,
                    self._orig_mass,
                    self._orig_friction,
                    self._orig_inertia,
                    orig_gainprm=self._orig_gainprm,
                    orig_biasprm=self._orig_biasprm,
                )
                self._physics_modified = False
            self._step_count = 0
            self._fault_active = False
        if options is None:
            return self.env.reset(seed=seed)
        return self.env.reset(seed=seed, options=options)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        if not self._fault_active and self._step_count >= self.perturbation.fault_onset_step:
            self._physics_modified = _apply_perturbation_from_orig(
                self.env,
                self.perturbation,
                self._orig_mass,
                self._orig_friction,
                self._orig_inertia,
                orig_gainprm=self._orig_gainprm,
                orig_biasprm=self._orig_biasprm,
                servo_mask=self._servo_mask,
                actuator_gain=self._actuator_gain,
            )
            self._fault_active = True

        arr = np.asarray(action, dtype=np.float32)
        low = self._act_low
        high = self._act_high
        if low is not None and high is not None:
            # Clip before actuator_gain so policies cannot bypass actuator degradation via saturation.
            arr = np.clip(arr, low, high)
        if self._fault_active and self._action_scale_arr is not None:
            arr = arr * self._action_scale_arr
            if low is not None and high is not None:
                arr = np.clip(arr, low, high)
        space_dtype = self._act_dtype
        if space_dtype is not None:
            arr = arr.astype(space_dtype, copy=False)
        out = self.env.step(arr)
        self._step_count += 1
        return out

    def close(self) -> None:
        if not self._closed:
            if self._physics_modified:
                _restore_nominal_from_orig(
                    self.env,
                    self.perturbation,
                    self._orig_mass,
                    self._orig_friction,
                    self._orig_inertia,
                    orig_gainprm=self._orig_gainprm,
                    orig_biasprm=self._orig_biasprm,
                )
                self._physics_modified = False
            self._step_count = 0
            self._fault_active = self.perturbation.fault_onset_step == 0
            self._closed = True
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
    mean_act_ms: float = 0.0
    mean_observe_ms: float = 0.0
    post_fault_episode_returns: tuple[float, ...] = ()
    mean_post_fault_return: float | None = None
    episode_lengths: tuple[int, ...] = ()
    mean_episode_length: float = 0.0
    premature_termination_rate: float = 0.0
    constraint_violation_rate: float = 0.0
    feasibility_weighted_return: float | None = None
    constrained_return: float | None = None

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
    env: Any | None = None,
    warmup_steps: int = 0,
    constraint: BehaviorConstraint | None = None,
    descriptor_fn: Callable[[Any, Any], Any] | None = None,
) -> RolloutSummary:
    """Run real perturbed MuJoCo rollouts and collect return, discounted return, end-to-end latency, and routing stats."""
    if num_episodes < 1:
        raise ValueError(f"num_episodes must be >= 1; got {num_episodes}.")
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1; got {max_steps}.")
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must lie in (0, 1]; got {gamma}.")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0; got {warmup_steps}.")

    owns_env = env is None
    active_env = make_perturbed_env(env_id, perturbation, env_kwargs=env_kwargs) if owns_env else env
    episode_returns: list[float] = []
    discounted_returns: list[float] = []
    post_fault_returns: list[float] = []
    episode_lengths: list[int] = []
    ep_viol_rates: list[float] = []
    ep_fwr: list[float] = []
    ep_constrained_returns: list[float] = []
    premature_terminations = 0
    initial_states: list[NDArray[np.float32]] = []
    fault_onset = int(perturbation.fault_onset_step)
    c_caps_np: NDArray[np.float64] | None = (
        np.asarray(constraint.descriptor_upper_caps(), dtype=np.float64)
        if constraint is not None
        else None
    )
    c_onset = int(constraint.onset_step) if constraint is not None else 0
    c_win = int(constraint.window_horizon) if constraint is not None else 25
    set_constraint_fn = getattr(agent, "set_constraint", None)
    has_set_constraint = callable(set_constraint_fn)
    if constraint is not None and descriptor_fn is None:
        from calibqd.datasets import get_task_hooks

        descriptor_fn, _ = get_task_hooks(constraint.task)
    mode_counts: dict[str, int] = {}
    total_steps = 0
    total_act_ms = 0.0
    total_observe_ms = 0.0
    s2_steps = 0
    s2_adapted_steps = 0
    niche_switch_steps = 0
    has_observe = callable(getattr(agent, "observe_transition", None))
    is_cuda = device.type == "cuda"

    try:
        if warmup_steps > 0:
            warm_seed = seed + 99_999
            torch.manual_seed(warm_seed)
            if is_cuda:
                torch.cuda.manual_seed_all(warm_seed)
            w_obs_raw, _ = active_env.reset(seed=warm_seed)
            w_obs_np = flatten_observation(w_obs_raw)
            agent.reset_episode()
            w_obs_t = torch.as_tensor(w_obs_np, dtype=torch.float32, device=device)
            if bool(np.all(np.isfinite(w_obs_np))):
                w_obs_t._calibqd_finite = True  # type: ignore[attr-defined]
            for _ in range(min(warmup_steps, max_steps)):
                w_act_out, _ = agent.act(w_obs_t)
                if isinstance(w_act_out, Tensor):
                    w_act_t = w_act_out.detach().to(device=device, dtype=torch.float32).reshape(-1)
                    w_act_np = w_act_t.cpu().numpy()
                else:
                    w_act_np = np.asarray(w_act_out, dtype=np.float32).reshape(-1)
                    w_act_t = torch.as_tensor(w_act_np, dtype=torch.float32, device=device)
                if bool(np.all(np.isfinite(w_act_np))):
                    w_act_t._calibqd_finite = True  # type: ignore[attr-defined]
                w_next_raw, w_rew, w_term, w_trunc, _ = active_env.step(w_act_np)
                w_next_np = flatten_observation(w_next_raw)
                w_done = bool(w_term or w_trunc)
                w_next_t: Tensor | None = None
                if has_observe or not w_done:
                    w_next_t = torch.as_tensor(w_next_np, dtype=torch.float32, device=device)
                    if bool(np.all(np.isfinite(w_next_np))):
                        w_next_t._calibqd_finite = True  # type: ignore[attr-defined]
                if has_observe:
                    assert w_next_t is not None
                    agent.observe_transition(w_obs_t, w_act_t, float(w_rew), w_next_t)
                if w_done:
                    break
                assert w_next_t is not None
                w_obs_t = w_next_t
            if is_cuda:
                torch.cuda.synchronize(device)
        for ep_idx in range(num_episodes):
            ep_seed = seed + ep_idx
            # Re-seed per episode so stochastic planners (e.g. MPPI) share paired RNG across agents.
            torch.manual_seed(ep_seed)
            if is_cuda:
                torch.cuda.manual_seed_all(ep_seed)

            obs_raw, _ = active_env.reset(seed=ep_seed)
            obs_np = flatten_observation(obs_raw)
            initial_states.append(obs_np.copy())
            agent.reset_episode()
            ep_return = 0.0
            ep_disc_return = 0.0
            ep_post_fault = 0.0
            ep_pre_onset_return = 0.0
            ep_steps = 0
            ep_terminated = False
            discount = 1.0
            active_obs: list[NDArray[np.float32]] = []
            active_acts: list[NDArray[np.float32]] = []
            active_rews: list[float] = []
            obs_tensor = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
            if bool(np.all(np.isfinite(obs_np))):
                obs_tensor._calibqd_finite = True  # type: ignore[attr-defined]

            for step_idx in range(max_steps):
                if constraint is not None and has_set_constraint and step_idx == c_onset:
                    assert c_caps_np is not None
                    set_constraint_fn(c_caps_np)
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
                if bool(np.all(np.isfinite(action_np))):
                    action_tensor._calibqd_finite = True  # type: ignore[attr-defined]

                next_obs_raw, reward, terminated, truncated, _ = active_env.step(action_np)
                next_obs_np = flatten_observation(next_obs_raw)
                reward_f = float(reward)

                done = terminated or truncated
                next_obs_tensor: Tensor | None = None
                if has_observe or not done:
                    next_obs_tensor = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
                    if bool(np.all(np.isfinite(next_obs_np))):
                        next_obs_tensor._calibqd_finite = True  # type: ignore[attr-defined]

                if has_observe:
                    assert next_obs_tensor is not None
                    if is_cuda:
                        torch.cuda.synchronize(device)
                    t_obs0 = time.perf_counter()
                    agent.observe_transition(obs_tensor, action_tensor, reward_f, next_obs_tensor)
                    if is_cuda:
                        torch.cuda.synchronize(device)
                    total_observe_ms += (time.perf_counter() - t_obs0) * 1000.0

                ep_return += reward_f
                ep_disc_return += discount * reward_f
                ep_steps += 1
                if step_idx >= fault_onset:
                    ep_post_fault += reward_f
                if constraint is not None:
                    if step_idx < c_onset:
                        ep_pre_onset_return += reward_f
                    else:
                        active_obs.append(obs_np.copy())
                        active_acts.append(action_np.copy())
                        active_rews.append(reward_f)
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

                if done:
                    ep_terminated = bool(terminated)
                    break
                assert next_obs_tensor is not None
                obs_np = next_obs_np
                obs_tensor = next_obs_tensor

            episode_returns.append(ep_return)
            discounted_returns.append(ep_disc_return)
            episode_lengths.append(ep_steps)
            if ep_terminated and ep_steps < max_steps:
                premature_terminations += 1
            if fault_onset > 0:
                post_fault_returns.append(ep_post_fault)
            if constraint is not None and c_caps_np is not None and descriptor_fn is not None:
                if active_acts:
                    obs_arr = np.stack(active_obs, axis=0)
                    act_arr = np.stack(active_acts, axis=0)
                    n_act = int(act_arr.shape[0])
                    finite_dims = np.isfinite(c_caps_np)
                    n_wins = 0
                    n_viol = 0
                    feasible_rew = ep_pre_onset_return
                    for w_start in range(0, n_act, c_win):
                        w_end = min(w_start + c_win, n_act)
                        d_win = np.asarray(
                            descriptor_fn(obs_arr[w_start:w_end], act_arr[w_start:w_end]),
                            dtype=np.float64,
                        ).reshape(-1)
                        violated = bool(np.any(d_win[finite_dims] > c_caps_np[finite_dims] + 1e-6))
                        n_wins += 1
                        if violated:
                            n_viol += 1
                        else:
                            feasible_rew += float(sum(active_rews[w_start:w_end]))
                    v_rate = float(n_viol / max(n_wins, 1))
                else:
                    v_rate = 0.0
                    feasible_rew = ep_return
                ep_viol_rates.append(v_rate)
                # Sign-safe feasibility-weighted return: equals R*(1-v) for R>=0 and penalizes violations when R<0.
                ep_fwr.append(float(ep_return - abs(ep_return) * v_rate))
                ep_constrained_returns.append(float(feasible_rew))
    finally:
        if owns_env:
            active_env.close()

    returns_arr = np.asarray(episode_returns, dtype=np.float64)
    disc_arr = np.asarray(discounted_returns, dtype=np.float64)
    denom = float(max(total_steps, 1))
    mean_act_ms = total_act_ms / denom
    mean_observe_ms = total_observe_ms / denom
    return RolloutSummary(
        perturbation=constraint.name if constraint is not None else perturbation.name,
        episode_returns=tuple(float(v) for v in episode_returns),
        mean_return=float(np.mean(returns_arr)),
        std_return=float(np.std(returns_arr, ddof=1)) if returns_arr.size > 1 else 0.0,
        mean_step_ms=mean_act_ms + mean_observe_ms,
        mode_counts=mode_counts,
        s2_rate=s2_steps / denom,
        niche_switch_rate=niche_switch_steps / denom,
        discounted_returns=tuple(float(v) for v in discounted_returns),
        mean_discounted_return=float(np.mean(disc_arr)),
        initial_states=tuple(initial_states),
        adapted_rate=(s2_adapted_steps / float(s2_steps)) if s2_steps > 0 else 0.0,
        mean_act_ms=mean_act_ms,
        mean_observe_ms=mean_observe_ms,
        post_fault_episode_returns=tuple(float(v) for v in post_fault_returns),
        mean_post_fault_return=(
            float(np.mean(np.asarray(post_fault_returns, dtype=np.float64)))
            if post_fault_returns
            else None
        ),
        episode_lengths=tuple(int(v) for v in episode_lengths),
        mean_episode_length=(
            float(np.mean(np.asarray(episode_lengths, dtype=np.float64)))
            if episode_lengths
            else 0.0
        ),
        premature_termination_rate=(
            float(premature_terminations / len(episode_lengths))
            if episode_lengths
            else 0.0
        ),
        constraint_violation_rate=(
            float(np.mean(np.asarray(ep_viol_rates, dtype=np.float64)))
            if ep_viol_rates
            else 0.0
        ),
        feasibility_weighted_return=(
            float(np.mean(np.asarray(ep_fwr, dtype=np.float64)))
            if ep_fwr
            else None
        ),
        constrained_return=(
            float(np.mean(np.asarray(ep_constrained_returns, dtype=np.float64)))
            if ep_constrained_returns
            else None
        ),
    )
