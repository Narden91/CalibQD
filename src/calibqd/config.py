"""Typed immutable configuration dataclasses for CalibQD runs."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class WorldModelConfig:
    latent_dim: int = 64
    hidden_dim: int = 256
    ensemble_size: int = 8
    horizon: int = 25
    online_window: int = 5
    gamma: float = 0.99
    aux_loss_weight: float = 0.2
    consistency_loss_weight: float = 0.1
    use_state_delta_anchor: bool = True

    def __post_init__(self) -> None:
        if self.latent_dim < 1 or self.hidden_dim < 1:
            raise ValueError("latent_dim and hidden_dim must be >= 1.")
        if self.ensemble_size < 2:
            raise ValueError("ensemble_size must be >= 2 to estimate spread.")
        if self.online_window < 1 or self.horizon < self.online_window:
            raise ValueError("Require 1 <= online_window <= horizon.")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must lie in (0, 1].")
        if (
            not math.isfinite(self.aux_loss_weight)
            or self.aux_loss_weight < 0.0
            or not math.isfinite(self.consistency_loss_weight)
            or self.consistency_loss_weight < 0.0
        ):
            raise ValueError("aux_loss_weight and consistency_loss_weight must be finite and >= 0.")


@dataclass(frozen=True)
class ConformalConfig:
    alpha: float = 0.10
    pac_delta: float | None = 0.10
    num_strata: int = 4
    fallback_strata: int = 3
    min_stratum_episodes: int = 40
    floor_quantile: float = 0.05
    u_max_quantile: float = 0.95
    pac_on_horizon: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1).")
        if self.pac_delta is not None and (not math.isfinite(self.pac_delta) or not 0.0 < self.pac_delta < 1.0):
            raise ValueError("pac_delta must be None or lie in (0, 1).")
        if self.fallback_strata < 1 or self.num_strata < self.fallback_strata:
            raise ValueError("Require 1 <= fallback_strata <= num_strata.")
        if self.min_stratum_episodes < 1:
            raise ValueError("min_stratum_episodes must be >= 1.")
        if not 0.0 <= self.floor_quantile <= 1.0:
            raise ValueError("floor_quantile must lie in [0, 1].")
        if not 0.0 < self.u_max_quantile <= 1.0:
            raise ValueError("u_max_quantile must lie in (0, 1].")


@dataclass(frozen=True)
class QDConfig:
    grid_dims: tuple[int, ...] = (10, 10)
    desc_ranges: tuple[tuple[float, float], ...] = ((0.0, 1.0), (0.0, 1.0))
    beta_val: float = 1.5
    beta_desc: float = 0.5
    learning_rate: float = 0.05
    sigma0: float = 0.2
    batch_size: int = 32
    num_emitters: int = 4
    iterations: int = 150
    residual_scale: float = 0.5
    auto_desc_ranges: bool = False

    def __post_init__(self) -> None:
        if not self.grid_dims or len(self.grid_dims) != len(self.desc_ranges):
            raise ValueError("grid_dims and desc_ranges must be non-empty with equal length.")
        if any(dim < 1 for dim in self.grid_dims):
            raise ValueError("All grid_dims entries must be >= 1.")
        if any(not (math.isfinite(lo) and math.isfinite(hi) and lo < hi) for lo, hi in self.desc_ranges):
            raise ValueError("Each desc_ranges pair must have finite bounds with lo < hi.")
        if (
            not math.isfinite(self.beta_val)
            or self.beta_val < 0.0
            or not math.isfinite(self.beta_desc)
            or self.beta_desc < 0.0
        ):
            raise ValueError("Uncertainty penalties must be finite and non-negative.")
        if (
            not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0.0
            or not math.isfinite(self.sigma0)
            or self.sigma0 <= 0.0
            or not math.isfinite(self.residual_scale)
            or self.residual_scale <= 0.0
        ):
            raise ValueError("learning_rate, sigma0, and residual_scale must be finite and positive.")
        if self.batch_size < 1 or self.num_emitters < 1 or self.iterations < 1:
            raise ValueError("batch_size, num_emitters, and iterations must be >= 1.")


@dataclass(frozen=True)
class AgentConfig:
    gamma: float = 0.99
    online_window: int = 5
    ucb_beta_val: float = 1.5
    ucb_kappa: float = 0.5
    ucb_discount: float = 0.95
    tau_oos_multiplier: float = 1.25
    residual_buffer_size: int = 48
    residual_min_steps: int = 10
    ridge_lambda: float = 1e-2
    mppi_horizon: int = 10
    mppi_samples: int = 64
    mppi_iterations: int = 4
    mppi_temperature: float = 0.5
    mppi_beta_uncertainty: float = 1.0
    allow_niche_switch: bool = True
    use_residual_adapter: bool = True
    confirm_windows: int = 2
    switch_margin: float | None = 0.0
    rollback_clean_windows: int = 3
    conformal_cusum_kappa: float = 0.30
    conformal_cusum_drift: float = 0.10
    conformal_cusum_threshold: float = 2.5
    conformal_cusum_max: float = 10.0
    mppi_reward_adapt: bool = True
    mppi_value_discount_under_shift: float = 0.5
    mppi_noise_sigma: float = 0.35
    mppi_action_prior_weight: float = 0.0
    mppi_prior_drift_decay: float = 0.0
    mppi_receding_blend: float = 0.25
    s2_replan_stride: int = 1
    switch_margin_uncertainty_scale: float = 0.0
    probe_nominal_every_windows: int = 0
    probe_nominal_margin: float = 0.0
    tier3_first_steps: int = 0
    detector_mode: str = "combined"
    # Controller, detector, and adapter options (defaults keep minimal baseline behavior).
    symmetric_alert_exit: bool = False
    disable_extreme_td_bypass: bool = False
    mppi_include_prior_sample: bool = False
    mppi_decouple_temp_from_prior: bool = False
    tier2_defer_mppi_on_reject: bool = False
    tier2_reject_cooldown_windows: int = 0
    tier2_prune_top_k: int = 0
    tier2_differential_margin: bool = False
    probe_require_nominal_dyn_clean: bool = False
    residual_bias_reg_lambda: float = 0.0
    residual_bias_clip_sigma: float = 0.0
    residual_drift_min_steps: int = 0
    adapter_type: str = "diagonal_affine"
    use_explicit_elite_bank: bool = False
    adapter_validate_oos_mse: bool = False
    use_conformal_desc_filter: bool = True
    mppi_constraint_penalty: float = 500.0

    def __post_init__(self) -> None:
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must lie in (0, 1].")
        if self.online_window < 1:
            raise ValueError("online_window must be >= 1.")
        if (
            not math.isfinite(self.ucb_beta_val)
            or self.ucb_beta_val < 0.0
            or not math.isfinite(self.ucb_kappa)
            or self.ucb_kappa < 0.0
        ):
            raise ValueError("ucb_beta_val and ucb_kappa must be finite and non-negative.")
        if not 0.0 < self.ucb_discount <= 1.0:
            raise ValueError("ucb_discount must lie in (0, 1].")
        if not math.isfinite(self.tau_oos_multiplier) or self.tau_oos_multiplier <= 0.0:
            raise ValueError("tau_oos_multiplier must be finite and positive.")
        if self.residual_min_steps < 1 or self.residual_buffer_size < self.residual_min_steps:
            raise ValueError("Require 1 <= residual_min_steps <= residual_buffer_size.")
        if self.mppi_horizon < 1 or self.mppi_samples < 1 or self.mppi_iterations < 1:
            raise ValueError("mppi_horizon, mppi_samples, and mppi_iterations must be >= 1.")
        if (
            not math.isfinite(self.mppi_temperature)
            or self.mppi_temperature <= 0.0
            or not math.isfinite(self.ridge_lambda)
            or self.ridge_lambda <= 0.0
        ):
            raise ValueError("mppi_temperature and ridge_lambda must be finite and positive.")
        if not math.isfinite(self.mppi_beta_uncertainty) or self.mppi_beta_uncertainty < 0.0:
            raise ValueError("mppi_beta_uncertainty must be finite and non-negative.")
        if self.confirm_windows < 1:
            raise ValueError("confirm_windows must be >= 1.")
        if self.switch_margin is not None and (
            not math.isfinite(self.switch_margin) or self.switch_margin < 0.0
        ):
            raise ValueError("switch_margin must be None or finite and non-negative.")
        if isinstance(self.rollback_clean_windows, bool) or self.rollback_clean_windows < 1:
            raise ValueError("rollback_clean_windows must be an integer >= 1.")
        if not math.isfinite(self.conformal_cusum_kappa) or not (0.0 < self.conformal_cusum_kappa < 1.0):
            raise ValueError("conformal_cusum_kappa must lie in (0, 1).")
        if not math.isfinite(self.conformal_cusum_drift) or self.conformal_cusum_drift < 0.0:
            raise ValueError("conformal_cusum_drift must be finite and non-negative.")
        if not math.isfinite(self.conformal_cusum_threshold) or self.conformal_cusum_threshold < 0.0:
            raise ValueError("conformal_cusum_threshold must be finite and non-negative.")
        if not math.isfinite(self.conformal_cusum_max) or self.conformal_cusum_max <= 0.0:
            raise ValueError("conformal_cusum_max must be finite and positive.")
        if not math.isfinite(self.mppi_value_discount_under_shift) or not (
            0.0 <= self.mppi_value_discount_under_shift <= 1.0
        ):
            raise ValueError("mppi_value_discount_under_shift must lie in [0, 1].")
        if not math.isfinite(self.mppi_noise_sigma) or self.mppi_noise_sigma <= 0.0:
            raise ValueError("mppi_noise_sigma must be finite and positive.")
        if not math.isfinite(self.mppi_action_prior_weight) or self.mppi_action_prior_weight < 0.0:
            raise ValueError("mppi_action_prior_weight must be finite and non-negative.")
        if not math.isfinite(self.mppi_prior_drift_decay) or self.mppi_prior_drift_decay < 0.0:
            raise ValueError("mppi_prior_drift_decay must be finite and non-negative.")
        if not math.isfinite(self.mppi_receding_blend) or not (0.0 <= self.mppi_receding_blend <= 1.0):
            raise ValueError("mppi_receding_blend must lie in [0, 1].")
        if isinstance(self.s2_replan_stride, bool) or self.s2_replan_stride < 1:
            raise ValueError("s2_replan_stride must be an integer >= 1.")
        if (
            not math.isfinite(self.switch_margin_uncertainty_scale)
            or self.switch_margin_uncertainty_scale < 0.0
        ):
            raise ValueError("switch_margin_uncertainty_scale must be finite and non-negative.")
        if isinstance(self.probe_nominal_every_windows, bool) or self.probe_nominal_every_windows < 0:
            raise ValueError("probe_nominal_every_windows must be an integer >= 0.")
        if not math.isfinite(self.probe_nominal_margin) or self.probe_nominal_margin < 0.0:
            raise ValueError("probe_nominal_margin must be finite and non-negative.")
        if isinstance(self.tier3_first_steps, bool) or self.tier3_first_steps < 0:
            raise ValueError("tier3_first_steps must be an integer >= 0.")
        if self.detector_mode not in {"combined", "rmse_only", "conformal_only", "conformal_dyn"}:
            raise ValueError(
                "detector_mode must be 'combined', 'rmse_only', 'conformal_only', or 'conformal_dyn'; "
                f"got {self.detector_mode!r}."
            )
        if isinstance(self.tier2_reject_cooldown_windows, bool) or self.tier2_reject_cooldown_windows < 0:
            raise ValueError("tier2_reject_cooldown_windows must be an integer >= 0.")
        if isinstance(self.tier2_prune_top_k, bool) or self.tier2_prune_top_k < 0:
            raise ValueError("tier2_prune_top_k must be an integer >= 0.")
        if not math.isfinite(self.residual_bias_reg_lambda) or self.residual_bias_reg_lambda < 0.0:
            raise ValueError("residual_bias_reg_lambda must be finite and >= 0.")
        if not math.isfinite(self.residual_bias_clip_sigma) or self.residual_bias_clip_sigma < 0.0:
            raise ValueError("residual_bias_clip_sigma must be finite and >= 0.")
        if isinstance(self.residual_drift_min_steps, bool) or self.residual_drift_min_steps < 0:
            raise ValueError("residual_drift_min_steps must be an integer >= 0.")
        if self.adapter_type not in {"diagonal_affine", "coupled_ridge", "online_sgd"}:
            raise ValueError(
                "adapter_type must be 'diagonal_affine', 'coupled_ridge', or 'online_sgd'; "
                f"got {self.adapter_type!r}."
            )
        if not math.isfinite(self.mppi_constraint_penalty) or self.mppi_constraint_penalty < 0.0:
            raise ValueError("mppi_constraint_penalty must be finite and >= 0.")


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 128
    epochs: int = 30
    steps_per_epoch: int = 100
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 10.0
    val_batches: int = 16
    patience: int = 6
    distill_epochs: int = 25
    distill_steps_per_epoch: int = 80
    distill_batch_size: int = 256
    distill_lr: float = 1e-3
    device: str = "auto"

    def __post_init__(self) -> None:
        if (
            self.batch_size < 1
            or self.epochs < 1
            or self.steps_per_epoch < 1
            or self.val_batches < 1
            or self.patience < 1
            or self.distill_epochs < 1
            or self.distill_steps_per_epoch < 1
            or self.distill_batch_size < 1
        ):
            raise ValueError("Training batch sizes, epochs, steps, val_batches, and patience must be >= 1.")
        if (
            not math.isfinite(self.lr)
            or self.lr <= 0.0
            or not math.isfinite(self.distill_lr)
            or self.distill_lr <= 0.0
            or not math.isfinite(self.grad_clip)
            or self.grad_clip <= 0.0
        ):
            raise ValueError("lr, distill_lr, and grad_clip must be finite and positive.")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError("weight_decay must be finite and non-negative.")


@dataclass(frozen=True)
class CalibQDConfig:
    seed: int = 42
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    conformal: ConformalConfig = field(default_factory=ConformalConfig)
    qd: QDConfig = field(default_factory=QDConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self) -> None:
        if not math.isclose(self.world_model.gamma, self.agent.gamma, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"world_model.gamma ({self.world_model.gamma}) must match "
                f"agent.gamma ({self.agent.gamma})."
            )
        if self.world_model.online_window != self.agent.online_window:
            raise ValueError(
                f"world_model.online_window ({self.world_model.online_window}) must match "
                f"agent.online_window ({self.agent.online_window})."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def from_json(cls, path: str | Path) -> CalibQDConfig:
        def _reject_nonfinite(constant: str) -> Any:
            raise ValueError(f"Non-finite JSON constant {constant!r} is not allowed in config.")

        raw = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
        if not isinstance(raw, Mapping):
            raise ValueError("Config JSON root must be an object.")
        seed_raw = raw.get("seed", 42)
        if isinstance(seed_raw, bool):
            raise ValueError("Config field 'seed' must be an integer, not a boolean.")

        sections: dict[str, dict[str, Any]] = {}
        for name in ("world_model", "conformal", "qd", "agent", "train"):
            sec = raw.get(name, {})
            if not isinstance(sec, Mapping):
                raise ValueError(f"Config section {name!r} must be a JSON object.")
            sections[name] = dict(sec)

        qd_raw = sections["qd"]
        if "grid_dims" in qd_raw:
            qd_raw["grid_dims"] = tuple(int(v) for v in qd_raw["grid_dims"])
        if "desc_ranges" in qd_raw:
            qd_raw["desc_ranges"] = tuple(
                (float(lo), float(hi)) for lo, hi in qd_raw["desc_ranges"]
            )
        return cls(
            seed=int(seed_raw),
            world_model=WorldModelConfig(**sections["world_model"]),
            conformal=ConformalConfig(**sections["conformal"]),
            qd=QDConfig(**qd_raw),
            agent=AgentConfig(**sections["agent"]),
            train=TrainConfig(**sections["train"]),
        )
