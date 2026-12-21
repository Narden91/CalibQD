"""Standalone Mondrian trajectory-clustered split-conformal calibrator.

Has zero dependency on MuJoCo or Minari so any PyTorch or NumPy ensemble
world model or critic can import it directly.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from calibqd.config import ConformalConfig

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class MondrianTable:
    horizon: int
    alpha: float
    num_strata: int
    bin_edges: FloatArray
    scales: FloatArray
    stratum_counts: tuple[int, ...]
    spread_floor: float
    u_max: float
    value_ref_scale: float = 1.0
    state_delta_ref_scale: float = 1.0
    dyn_rmse_threshold: float | None = None

    def stratum_index(self, pred_returns: FloatArray) -> NDArray[np.intp]:
        # side="left" keeps values equal to each upper bin edge inside the same stratum as fit_horizon.
        return np.searchsorted(self.bin_edges, pred_returns, side="left")

    def scale(self, pred_returns: ArrayLike, raw_spreads: ArrayLike) -> FloatArray:
        preds = _as_1d_float(pred_returns, "pred_returns")
        spreads = _as_1d_float(raw_spreads, "raw_spreads")
        _check_same_length(preds, spreads)
        strata = self.stratum_index(preds)
        clamped = np.maximum(spreads, self.spread_floor)
        return self.scales[strata] * clamped


def _as_1d_float(values: ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a non-empty finite 1D array.")
    return arr


def _check_same_length(*arrays: FloatArray) -> None:
    lengths = {a.size for a in arrays}
    if len(lengths) != 1:
        raise ValueError(f"Mismatched array lengths: {sorted(lengths)}")


def _exact_split_conformal_quantile(scores: FloatArray, alpha: float) -> float:
    m = scores.size
    rank = math.ceil((m + 1) * (1.0 - alpha))
    if rank > m:
        return math.inf
    return float(np.sort(scores)[rank - 1])


def _exact_pac_split_conformal_quantile(scores: FloatArray, alpha: float, delta_stratum: float) -> float:
    """Select smallest r in {1..m} with P(Beta(r, m+1-r) >= 1-alpha) >= 1-delta_stratum in log-space."""
    m = scores.size
    target = 1.0 - delta_stratum
    log_q = math.log(1.0 - alpha)
    log_a = math.log(alpha)
    lgamma_m1 = math.lgamma(m + 1)
    cdf = 0.0
    for j in range(m):
        log_pmf = lgamma_m1 - math.lgamma(j + 1) - math.lgamma(m - j + 1) + j * log_q + (m - j) * log_a
        cdf += math.exp(min(log_pmf, 0.0))
        if cdf >= target:
            return float(np.sort(scores)[j])
    return math.inf


def _select_stratum_count(num_episodes: int, config: ConformalConfig) -> int:
    if num_episodes >= config.num_strata * config.min_stratum_episodes:
        return config.num_strata
    if num_episodes >= config.fallback_strata * config.min_stratum_episodes:
        return config.fallback_strata
    min_needed = config.fallback_strata * config.min_stratum_episodes
    raise ValueError(
        f"Need at least {min_needed} calibration episodes "
        f"({config.fallback_strata} strata x {config.min_stratum_episodes}); got {num_episodes}."
    )


class MondrianEnsembleCalibrator:
    """Fits paired Mondrian conformal scale tables across rollout horizons (e.g. w=5, H=25)."""

    def __init__(self, config: ConformalConfig | None = None) -> None:
        self.config = config or ConformalConfig()
        self._tables: dict[int, MondrianTable] = {}

    @property
    def horizons(self) -> tuple[int, ...]:
        return tuple(sorted(self._tables))

    def get_table(self, horizon: int) -> MondrianTable:
        if horizon not in self._tables:
            raise KeyError(f"Horizon {horizon} is not fitted. Fitted: {self.horizons}")
        return self._tables[horizon]

    def fit_horizon(
        self,
        horizon: int,
        pred_returns: ArrayLike,
        target_returns: ArrayLike,
        raw_spreads: ArrayLike,
        *,
        value_ref_scale: float = 1.0,
        state_delta_ref_scale: float = 1.0,
        use_pac: bool | None = None,
        dyn_rmse_threshold: float | None = None,
    ) -> MondrianTable:
        """Fit one Mondrian scale table using one independent slice per calibration episode."""
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1; got {horizon}.")
        val_ref = float(value_ref_scale)
        dyn_ref = float(state_delta_ref_scale)
        if not math.isfinite(val_ref) or val_ref < 0.0:
            raise ValueError(f"value_ref_scale must be finite and non-negative; got {value_ref_scale}.")
        if not math.isfinite(dyn_ref) or dyn_ref < 0.0:
            raise ValueError(
                f"state_delta_ref_scale must be finite and non-negative; got {state_delta_ref_scale}."
            )
        dyn_thresh: float | None = None
        if dyn_rmse_threshold is not None:
            dyn_thresh = float(dyn_rmse_threshold)
            if not math.isfinite(dyn_thresh) or dyn_thresh <= 0.0:
                raise ValueError(
                    f"dyn_rmse_threshold must be None or finite and positive; got {dyn_rmse_threshold}."
                )
        apply_pac = (self.config.pac_delta is not None) and (True if use_pac is None else bool(use_pac))
        preds = _as_1d_float(pred_returns, "pred_returns")
        targets = _as_1d_float(target_returns, "target_returns")
        spreads = _as_1d_float(raw_spreads, "raw_spreads")
        _check_same_length(preds, targets, spreads)
        if np.any(spreads < 0.0):
            raise ValueError("raw_spreads must be non-negative.")

        num_strata = _select_stratum_count(preds.size, self.config)
        spread_floor = max(float(np.quantile(spreads, self.config.floor_quantile)), 1e-6)
        residuals = np.abs(preds - targets) / np.maximum(spreads, spread_floor)

        # Rank-split sorted predictions so every stratum keeps >= min_stratum_episodes even with ties.
        order = np.argsort(preds, kind="mergesort")
        groups = np.array_split(order, num_strata)
        bin_edges = np.array([preds[g[-1]] for g in groups[:-1]], dtype=np.float64)
        if apply_pac:
            assert self.config.pac_delta is not None
            delta_stratum = self.config.pac_delta / len(groups)
            scales = np.array(
                [
                    _exact_pac_split_conformal_quantile(residuals[g], self.config.alpha, delta_stratum)
                    for g in groups
                ],
                dtype=np.float64,
            )
        else:
            scales = np.array(
                [_exact_split_conformal_quantile(residuals[g], self.config.alpha) for g in groups],
                dtype=np.float64,
            )
        bin_edges.setflags(write=False)
        scales.setflags(write=False)
        counts = tuple(int(g.size) for g in groups)

        # Evaluate calibrated spread on calibration slices to lock the 95th-percentile u_max filter.
        cal_spreads = np.empty_like(spreads)
        for g_idx, group in enumerate(groups):
            cal_spreads[group] = scales[g_idx] * np.maximum(spreads[group], spread_floor)
        finite_cal = cal_spreads[np.isfinite(cal_spreads)]
        u_max = float(np.quantile(finite_cal, self.config.u_max_quantile)) if finite_cal.size else math.inf

        table = MondrianTable(
            horizon=horizon,
            alpha=self.config.alpha,
            num_strata=num_strata,
            bin_edges=bin_edges,
            scales=scales,
            stratum_counts=counts,
            spread_floor=spread_floor,
            u_max=u_max,
            value_ref_scale=max(val_ref, 1e-8),
            state_delta_ref_scale=max(dyn_ref, 1e-8),
            dyn_rmse_threshold=dyn_thresh,
        )
        self._tables[horizon] = table
        return table

    def combine_spreads(
        self,
        horizon: int,
        value_spreads: ArrayLike,
        state_delta_spreads: ArrayLike | None,
        source: str = "value",
    ) -> FloatArray:
        """Combine value and state-delta spreads using calibration-only reference scales."""
        val = _as_1d_float(value_spreads, "value_spreads")
        if source == "value":
            return val
        if source not in {"state_delta", "max"}:
            raise ValueError("source must be 'value', 'state_delta', or 'max'.")
        if state_delta_spreads is None:
            raise ValueError(
                f"state_delta_spreads is required when source={source!r}; got None."
            )
        dyn = _as_1d_float(state_delta_spreads, "state_delta_spreads")
        _check_same_length(val, dyn)
        if source == "state_delta":
            return dyn
        table = self.get_table(horizon)
        return np.maximum(val / table.value_ref_scale, dyn / table.state_delta_ref_scale)

    def fit(
        self,
        horizon_records: Mapping[int, tuple[ArrayLike, ArrayLike, ArrayLike]],
    ) -> MondrianEnsembleCalibrator:
        for horizon, (preds, targets, spreads) in horizon_records.items():
            self.fit_horizon(horizon, preds, targets, spreads)
        return self

    def scale(self, horizon: int, pred_returns: ArrayLike, raw_spreads: ArrayLike) -> FloatArray:
        return self.get_table(horizon).scale(pred_returns, raw_spreads)

    def u_max(self, horizon: int) -> float:
        return self.get_table(horizon).u_max

    def stratum_coverage(
        self,
        horizon: int,
        pred_returns: ArrayLike,
        target_returns: ArrayLike,
        raw_spreads: ArrayLike,
    ) -> dict[int, float]:
        """Compute empirical error coverage per Mondrian stratum on a held-out test split."""
        table = self.get_table(horizon)
        preds = _as_1d_float(pred_returns, "pred_returns")
        targets = _as_1d_float(target_returns, "target_returns")
        spreads = _as_1d_float(raw_spreads, "raw_spreads")
        _check_same_length(preds, targets, spreads)
        if np.any(spreads < 0.0):
            raise ValueError("raw_spreads must be non-negative.")

        cal_bounds = table.scale(preds, spreads)
        covered = np.abs(preds - targets) <= cal_bounds
        strata = table.stratum_index(preds)
        return {
            g: float(np.mean(covered[strata == g]))
            for g in range(table.num_strata)
            if np.any(strata == g)
        }
