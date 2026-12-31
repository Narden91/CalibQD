"""Standalone Mondrian trajectory-clustered split-conformal calibrator.

Has zero dependency on MuJoCo or Minari so any PyTorch or NumPy ensemble
world model or critic can import it directly.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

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
    cal_scores: tuple[FloatArray, ...] | None = None
    cal_dyn_errs: FloatArray | None = None
    cal_dyn_errs_by_stratum: tuple[FloatArray, ...] | None = None
    dyn_rmse_thresholds_by_stratum: FloatArray | None = None
    step_dyn_rmse_threshold: float | None = None
    cal_dyn_median: float | None = None
    stratum_dyn_medians: dict[int, float] | None = None
    stratum_dyn_q80s: dict[int, float] | None = None
    desc_scales: FloatArray | None = None
    desc_spread_floors: FloatArray | None = None

    def stratum_index(self, pred_returns: FloatArray) -> NDArray[np.intp]:
        # side="left" keeps values equal to each upper bin edge inside the same stratum as fit_horizon.
        return np.searchsorted(self.bin_edges, pred_returns, side="left")

    def _stratum_for_scalar(self, pred_return: float) -> int:
        return int(np.searchsorted(self.bin_edges, float(pred_return), side="left"))

    def dyn_errs_for_pred(self, pred_return: float) -> FloatArray | None:
        if self.cal_dyn_errs is None:
            return None
        if self.cal_dyn_errs_by_stratum is not None:
            stratum = self._stratum_for_scalar(pred_return)
            if 0 <= stratum < len(self.cal_dyn_errs_by_stratum) and self.cal_dyn_errs_by_stratum[stratum].size > 0:
                return self.cal_dyn_errs_by_stratum[stratum]
        return self.cal_dyn_errs

    def dyn_median_for_pred(self, pred_return: float) -> float | None:
        if self.cal_dyn_errs is None:
            return None
        if self.stratum_dyn_medians is not None:
            stratum = self._stratum_for_scalar(pred_return)
            if stratum in self.stratum_dyn_medians:
                return float(self.stratum_dyn_medians[stratum])
        if self.cal_dyn_median is not None:
            return float(self.cal_dyn_median)
        errs = self.dyn_errs_for_pred(pred_return)
        if errs is None or errs.size == 0:
            return None
        return float(np.median(errs))

    def dyn_q80_for_pred(self, pred_return: float) -> float | None:
        if self.cal_dyn_errs is None:
            return None
        if self.stratum_dyn_q80s is not None:
            stratum = self._stratum_for_scalar(pred_return)
            if stratum in self.stratum_dyn_q80s:
                return float(self.stratum_dyn_q80s[stratum])
        errs = self.dyn_errs_for_pred(pred_return)
        if errs is None or errs.size == 0:
            return None
        return float(np.quantile(errs, 0.80))

    def dyn_rmse_threshold_for_pred(self, pred_return: float) -> float | None:
        if self.dyn_rmse_thresholds_by_stratum is not None:
            stratum = self._stratum_for_scalar(pred_return)
            if 0 <= stratum < self.dyn_rmse_thresholds_by_stratum.size:
                return float(self.dyn_rmse_thresholds_by_stratum[stratum])
        return self.dyn_rmse_threshold

    def scale(self, pred_returns: ArrayLike, raw_spreads: ArrayLike) -> FloatArray:
        preds = _as_1d_float(pred_returns, "pred_returns")
        spreads = _as_1d_float(raw_spreads, "raw_spreads")
        _check_same_length(preds, spreads)
        strata = self.stratum_index(preds)
        clamped = np.maximum(spreads, self.spread_floor)
        return self.scales[strata] * clamped

    def scale_descriptor(self, raw_desc_spreads: ArrayLike) -> FloatArray:
        """Compute calibrated per-dimension descriptor error bounds u_desc_cal^(H)."""
        spreads = np.asarray(raw_desc_spreads, dtype=np.float64)
        squeeze = spreads.ndim == 1
        if squeeze:
            spreads = spreads[None, :]
        if spreads.ndim != 2 or spreads.shape[0] < 1 or not np.all(np.isfinite(spreads)):
            raise ValueError(f"raw_desc_spreads must be finite 1D/2D array; got shape {spreads.shape}.")
        if np.any(spreads < 0.0):
            raise ValueError("raw_desc_spreads must be non-negative.")
        if self.desc_scales is None or self.desc_spread_floors is None:
            out = spreads.copy()
        else:
            if spreads.shape[1] != self.desc_scales.size:
                raise ValueError(
                    f"raw_desc_spreads dim {spreads.shape[1]} != calibrated desc_dim {self.desc_scales.size}."
                )
            clamped = np.maximum(spreads, self.desc_spread_floors[None, :])
            cal_u = self.desc_scales[None, :] * clamped
            # Preserve Theorem 1 (>= cal_u) while giving action-only dims (open-loop scale == 0)
            # a 1-sigma closed-loop ensemble spread safety buffer.
            zero_scale = self.desc_scales == 0.0
            out = np.where(zero_scale[None, :], np.maximum(cal_u, spreads), cal_u)
        return out[0] if squeeze else out

    def to_dict(self) -> dict[str, Any]:
        """Serialize table to pure JSON-safe Python primitives (no torch/pickle dependency)."""
        return {
            "horizon": int(self.horizon),
            "alpha": _encode_float(self.alpha),
            "num_strata": int(self.num_strata),
            "bin_edges": _encode_float_array(self.bin_edges),
            "scales": _encode_float_array(self.scales),
            "stratum_counts": [int(c) for c in self.stratum_counts],
            "spread_floor": _encode_float(self.spread_floor),
            "u_max": _encode_float(self.u_max),
            "value_ref_scale": _encode_float(self.value_ref_scale),
            "state_delta_ref_scale": _encode_float(self.state_delta_ref_scale),
            "dyn_rmse_threshold": None if self.dyn_rmse_threshold is None else _encode_float(self.dyn_rmse_threshold),
            "cal_scores": None if self.cal_scores is None else [_encode_float_array(arr) for arr in self.cal_scores],
            "cal_dyn_errs": None if self.cal_dyn_errs is None else _encode_float_array(self.cal_dyn_errs),
            "cal_dyn_errs_by_stratum": (
                None
                if self.cal_dyn_errs_by_stratum is None
                else [_encode_float_array(arr) for arr in self.cal_dyn_errs_by_stratum]
            ),
            "dyn_rmse_thresholds_by_stratum": (
                None
                if self.dyn_rmse_thresholds_by_stratum is None
                else _encode_float_array(self.dyn_rmse_thresholds_by_stratum)
            ),
            "step_dyn_rmse_threshold": (
                None if self.step_dyn_rmse_threshold is None else _encode_float(self.step_dyn_rmse_threshold)
            ),
            "cal_dyn_median": None if self.cal_dyn_median is None else _encode_float(self.cal_dyn_median),
            "stratum_dyn_medians": (
                None
                if self.stratum_dyn_medians is None
                else {str(int(k)): _encode_float(v) for k, v in self.stratum_dyn_medians.items()}
            ),
            "stratum_dyn_q80s": (
                None
                if self.stratum_dyn_q80s is None
                else {str(int(k)): _encode_float(v) for k, v in self.stratum_dyn_q80s.items()}
            ),
            "desc_scales": None if self.desc_scales is None else _encode_float_array(self.desc_scales),
            "desc_spread_floors": (
                None if self.desc_spread_floors is None else _encode_float_array(self.desc_spread_floors)
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MondrianTable:
        """Reconstruct a MondrianTable from ``to_dict()`` with read-only NumPy arrays preserved."""
        cal_scores_raw = data.get("cal_scores")
        cal_scores = (
            None if cal_scores_raw is None else tuple(_decode_float_array(arr) for arr in cal_scores_raw)
        )
        cal_dyn_errs_raw = data.get("cal_dyn_errs")
        cal_dyn_errs = None if cal_dyn_errs_raw is None else _decode_float_array(cal_dyn_errs_raw)
        cal_dyn_by_s_raw = data.get("cal_dyn_errs_by_stratum")
        cal_dyn_by_s = (
            None if cal_dyn_by_s_raw is None else tuple(_decode_float_array(arr) for arr in cal_dyn_by_s_raw)
        )
        dyn_thr_by_s_raw = data.get("dyn_rmse_thresholds_by_stratum")
        dyn_thr_by_s = None if dyn_thr_by_s_raw is None else _decode_float_array(dyn_thr_by_s_raw)

        cal_dyn_median_raw = data.get("cal_dyn_median")
        if cal_dyn_median_raw is not None:
            cal_dyn_median: float | None = _decode_float(cal_dyn_median_raw)
        elif cal_dyn_errs is not None and cal_dyn_errs.size > 0:
            cal_dyn_median = float(np.median(cal_dyn_errs))
        else:
            cal_dyn_median = None

        stratum_meds_raw = data.get("stratum_dyn_medians")
        if stratum_meds_raw is not None:
            stratum_dyn_medians: dict[int, float] | None = {
                int(k): _decode_float(v) for k, v in stratum_meds_raw.items()
            }
        elif cal_dyn_by_s is not None:
            stratum_dyn_medians = {
                g_idx: float(np.median(dg)) for g_idx, dg in enumerate(cal_dyn_by_s) if dg.size > 0
            }
        else:
            stratum_dyn_medians = None

        stratum_q80s_raw = data.get("stratum_dyn_q80s")
        if stratum_q80s_raw is not None:
            stratum_dyn_q80s: dict[int, float] | None = {
                int(k): _decode_float(v) for k, v in stratum_q80s_raw.items()
            }
        elif cal_dyn_by_s is not None:
            stratum_dyn_q80s = {
                g_idx: float(np.quantile(dg, 0.80)) for g_idx, dg in enumerate(cal_dyn_by_s) if dg.size > 0
            }
        else:
            stratum_dyn_q80s = None

        return cls(
            horizon=int(data["horizon"]),
            alpha=_decode_float(data["alpha"]),
            num_strata=int(data["num_strata"]),
            bin_edges=_decode_float_array(data["bin_edges"]),
            scales=_decode_float_array(data["scales"]),
            stratum_counts=tuple(int(c) for c in data["stratum_counts"]),
            spread_floor=_decode_float(data["spread_floor"]),
            u_max=_decode_float(data["u_max"]),
            value_ref_scale=_decode_float(data.get("value_ref_scale", 1.0)),
            state_delta_ref_scale=_decode_float(data.get("state_delta_ref_scale", 1.0)),
            dyn_rmse_threshold=(
                None if data.get("dyn_rmse_threshold") is None else _decode_float(data["dyn_rmse_threshold"])
            ),
            cal_scores=cal_scores,
            cal_dyn_errs=cal_dyn_errs,
            cal_dyn_errs_by_stratum=cal_dyn_by_s,
            dyn_rmse_thresholds_by_stratum=dyn_thr_by_s,
            step_dyn_rmse_threshold=(
                None
                if data.get("step_dyn_rmse_threshold") is None
                else _decode_float(data["step_dyn_rmse_threshold"])
            ),
            cal_dyn_median=cal_dyn_median,
            stratum_dyn_medians=stratum_dyn_medians,
            stratum_dyn_q80s=stratum_dyn_q80s,
            desc_scales=None if data.get("desc_scales") is None else _decode_float_array(data["desc_scales"]),
            desc_spread_floors=(
                None
                if data.get("desc_spread_floors") is None
                else _decode_float_array(data["desc_spread_floors"])
            ),
        )


def _encode_float(value: float) -> float | str:
    val = float(value)
    if math.isnan(val):
        raise ValueError("Cannot serialize NaN in MondrianTable.")
    if math.isinf(val):
        return "inf" if val > 0.0 else "-inf"
    return val


def _decode_float(value: Any) -> float:
    val = float(value)
    if math.isnan(val):
        raise ValueError("Cannot deserialize NaN in MondrianTable.")
    return val


def _encode_float_array(arr: FloatArray) -> list[float | str]:
    return [_encode_float(float(x)) for x in np.asarray(arr, dtype=np.float64).reshape(-1)]


def _decode_float_array(values: Any) -> FloatArray:
    arr = np.array([_decode_float(x) for x in values], dtype=np.float64)
    arr.setflags(write=False)
    return arr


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


def _assign_strata_from_edges(
    preds: FloatArray, edges: FloatArray
) -> tuple[FloatArray, list[NDArray[np.intp]]]:
    """Deduplicate edges and drop boundaries that produce empty strata under searchsorted(side='left')."""
    unique_edges = np.unique(edges) if edges.size > 0 else np.empty((0,), dtype=np.float64)
    if unique_edges.size == 0:
        return unique_edges, [np.arange(preds.size, dtype=np.intp)]
    kept: list[float] = []
    prev_count = 0
    n = int(preds.size)
    for edge in unique_edges:
        cum = int(np.sum(preds <= edge))
        if prev_count < cum < n:
            kept.append(float(edge))
            prev_count = cum
    clean_edges = np.array(kept, dtype=np.float64)
    ids = np.searchsorted(clean_edges, preds, side="left")
    groups = [np.flatnonzero(ids == g_idx) for g_idx in range(clean_edges.size + 1)]
    return clean_edges, groups


def _fit_internal_strata(
    preds: FloatArray, target_strata: int, min_stratum_episodes: int
) -> tuple[FloatArray, list[NDArray[np.intp]]]:
    """Construct tie-safe Mondrian bin edges whose searchsorted lookup strata match calibration groups."""
    if target_strata <= 1 or preds.size == 0:
        return np.empty((0,), dtype=np.float64), [np.arange(preds.size, dtype=np.intp)]
    order = np.argsort(preds, kind="mergesort")
    raw_groups = list(np.array_split(order, target_strata))
    raw_edges = np.array([preds[g[-1]] for g in raw_groups[:-1]], dtype=np.float64)
    clean_edges, groups = _assign_strata_from_edges(preds, raw_edges)
    # Merge any boundary whose adjacent stratum fell below min_stratum_episodes due to ties.
    while len(groups) > 1 and any(g.size < min_stratum_episodes for g in groups):
        sizes = [g.size for g in groups]
        smallest = int(np.argmin(sizes))
        if smallest == 0:
            drop_edge = 0
        elif smallest == len(groups) - 1:
            drop_edge = clean_edges.size - 1
        else:
            drop_edge = smallest - 1 if sizes[smallest - 1] <= sizes[smallest + 1] else smallest
        clean_edges = np.delete(clean_edges, drop_edge)
        ids = np.searchsorted(clean_edges, preds, side="left")
        groups = [np.flatnonzero(ids == g_idx) for g_idx in range(clean_edges.size + 1)]
    return clean_edges, groups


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
        cal_dyn_errs: ArrayLike | None = None,
        step_dyn_rmse_threshold: float | None = None,
        spread_floor: float | None = None,
        bin_edges: ArrayLike | None = None,
        pred_descriptors: ArrayLike | None = None,
        target_descriptors: ArrayLike | None = None,
        raw_desc_spreads: ArrayLike | None = None,
        desc_spread_floors: ArrayLike | None = None,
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
        step_dyn_thresh: float | None = None
        if step_dyn_rmse_threshold is not None:
            step_dyn_thresh = float(step_dyn_rmse_threshold)
            if not math.isfinite(step_dyn_thresh) or step_dyn_thresh <= 0.0:
                raise ValueError(
                    f"step_dyn_rmse_threshold must be None or finite and positive; got {step_dyn_rmse_threshold}."
                )
        raw_dyn_arr: FloatArray | None = None
        sorted_dyn_errs: FloatArray | None = None
        if cal_dyn_errs is not None:
            dyn_arr = _as_1d_float(cal_dyn_errs, "cal_dyn_errs")
            if np.any(dyn_arr < 0.0):
                raise ValueError("cal_dyn_errs must be non-negative.")
            raw_dyn_arr = dyn_arr
            sorted_dyn_errs = np.sort(dyn_arr)
            sorted_dyn_errs.setflags(write=False)
        apply_pac = (self.config.pac_delta is not None) and (True if use_pac is None else bool(use_pac))
        preds = _as_1d_float(pred_returns, "pred_returns")
        targets = _as_1d_float(target_returns, "target_returns")
        spreads = _as_1d_float(raw_spreads, "raw_spreads")
        _check_same_length(preds, targets, spreads)
        if np.any(spreads < 0.0):
            raise ValueError("raw_spreads must be non-negative.")

        if spread_floor is not None:
            floor_val = float(spread_floor)
            if not math.isfinite(floor_val) or floor_val < 0.0:
                raise ValueError(f"spread_floor must be None or finite and non-negative; got {spread_floor}.")
            resolved_spread_floor = max(floor_val, 1e-6)
        else:
            resolved_spread_floor = max(float(np.quantile(spreads, self.config.floor_quantile)), 1e-6)
        residuals = np.abs(preds - targets) / np.maximum(spreads, resolved_spread_floor)

        if bin_edges is not None:
            edges_arr = np.asarray(bin_edges, dtype=np.float64).reshape(-1)
            if edges_arr.size > 0 and not np.all(np.isfinite(edges_arr)):
                raise ValueError("bin_edges must be finite.")
            if edges_arr.size > 1 and np.any(np.diff(edges_arr) < 0.0):
                raise ValueError("bin_edges must be sorted in non-decreasing order.")
            num_strata = int(edges_arr.size + 1)
            stratum_ids = np.searchsorted(edges_arr, preds, side="left")
            groups = [np.flatnonzero(stratum_ids == g_idx) for g_idx in range(num_strata)]
            resolved_bin_edges = edges_arr.astype(np.float64, copy=True)
            # Guard external bin_edges symmetrically (identical for PAC and split) against empty or
            # under-populated strata whenever preds has enough episodes to satisfy min_stratum_episodes.
            has_empty = any(g.size == 0 for g in groups)
            has_sparse = preds.size >= self.config.min_stratum_episodes and any(
                g.size < self.config.min_stratum_episodes for g in groups
            )
            if (has_empty or has_sparse) and len(groups) > 1:
                if preds.size >= self.config.fallback_strata * self.config.min_stratum_episodes:
                    target_strata = _select_stratum_count(preds.size, self.config)
                else:
                    target_strata = max(1, min(len(groups), preds.size // self.config.min_stratum_episodes))
                resolved_bin_edges, groups = _fit_internal_strata(
                    preds, target_strata, self.config.min_stratum_episodes
                )
                num_strata = len(groups)
        else:
            target_strata = _select_stratum_count(preds.size, self.config)
            resolved_bin_edges, groups = _fit_internal_strata(
                preds, target_strata, self.config.min_stratum_episodes
            )
            num_strata = len(groups)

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
        resolved_bin_edges.setflags(write=False)
        scales.setflags(write=False)
        counts = tuple(int(g.size) for g in groups)
        cal_scores_list: list[FloatArray] = []
        for g in groups:
            sorted_g = np.sort(residuals[g]).astype(np.float64, copy=False)
            sorted_g.setflags(write=False)
            cal_scores_list.append(sorted_g)
        cal_scores = tuple(cal_scores_list)

        cal_dyn_errs_by_stratum: tuple[FloatArray, ...] | None = None
        dyn_rmse_thresholds_by_stratum: FloatArray | None = None
        cal_dyn_median: float | None = (
            float(np.median(sorted_dyn_errs)) if sorted_dyn_errs is not None and sorted_dyn_errs.size > 0 else None
        )
        stratum_dyn_medians: dict[int, float] | None = None
        stratum_dyn_q80s: dict[int, float] | None = None
        if raw_dyn_arr is not None and raw_dyn_arr.size == preds.size:
            dyn_g_list: list[FloatArray] = []
            dyn_thr_list: list[float] = []
            stratum_dyn_medians = {}
            stratum_dyn_q80s = {}
            for g_idx, g in enumerate(groups):
                sorted_dg = np.sort(raw_dyn_arr[g]).astype(np.float64, copy=False)
                sorted_dg.setflags(write=False)
                dyn_g_list.append(sorted_dg)
                if sorted_dg.size > 0:
                    dyn_thr_list.append(max(float(np.quantile(sorted_dg, 0.95)) * 1.75, 1e-6))
                    stratum_dyn_medians[g_idx] = float(np.median(sorted_dg))
                    stratum_dyn_q80s[g_idx] = float(np.quantile(sorted_dg, 0.80))
                else:
                    dyn_thr_list.append(dyn_thresh if dyn_thresh is not None else math.inf)
            cal_dyn_errs_by_stratum = tuple(dyn_g_list)
            if dyn_thresh is not None:
                dyn_rmse_thresholds_by_stratum = np.array(dyn_thr_list, dtype=np.float64)
                dyn_rmse_thresholds_by_stratum.setflags(write=False)

        # Evaluate calibrated spread on calibration slices to lock the 95th-percentile u_max filter.
        cal_spreads = np.empty_like(spreads)
        for g_idx, group in enumerate(groups):
            cal_spreads[group] = scales[g_idx] * np.maximum(spreads[group], resolved_spread_floor)
        finite_cal = cal_spreads[np.isfinite(cal_spreads)]
        u_max = float(np.quantile(finite_cal, self.config.u_max_quantile)) if finite_cal.size else math.inf

        desc_scales_out: FloatArray | None = None
        desc_floors_out: FloatArray | None = None
        if pred_descriptors is not None or target_descriptors is not None or raw_desc_spreads is not None:
            if pred_descriptors is None or target_descriptors is None or raw_desc_spreads is None:
                raise ValueError(
                    "pred_descriptors, target_descriptors, and raw_desc_spreads must all be supplied together."
                )
            p_desc = np.asarray(pred_descriptors, dtype=np.float64)
            t_desc = np.asarray(target_descriptors, dtype=np.float64)
            s_desc = np.asarray(raw_desc_spreads, dtype=np.float64)
            if p_desc.ndim != 2 or p_desc.shape != t_desc.shape or p_desc.shape != s_desc.shape:
                raise ValueError(
                    f"Descriptor arrays must share shape [N, Dc]; got {p_desc.shape}, {t_desc.shape}, {s_desc.shape}."
                )
            if p_desc.shape[0] != preds.size or p_desc.shape[1] < 1:
                raise ValueError(
                    f"Descriptor arrays must have {preds.size} rows and Dc >= 1; got {p_desc.shape}."
                )
            if not (np.all(np.isfinite(p_desc)) and np.all(np.isfinite(t_desc)) and np.all(np.isfinite(s_desc))):
                raise ValueError("Descriptor calibration arrays must be finite.")
            if np.any(s_desc < 0.0):
                raise ValueError("raw_desc_spreads must be non-negative.")
            desc_dim = int(p_desc.shape[1])
            if desc_spread_floors is not None:
                floors_arr = np.asarray(desc_spread_floors, dtype=np.float64).reshape(-1)
                if floors_arr.size != desc_dim or not np.all(np.isfinite(floors_arr)) or np.any(floors_arr < 0.0):
                    raise ValueError(
                        f"desc_spread_floors must be finite non-negative of length {desc_dim}."
                    )
                desc_floors_out = np.maximum(floors_arr, 1e-4)
            else:
                desc_floors_out = np.maximum(
                    np.quantile(s_desc, self.config.floor_quantile, axis=0).astype(np.float64), 1e-4
                )
            desc_res = np.abs(p_desc - t_desc) / np.maximum(s_desc, desc_floors_out[None, :])
            if apply_pac:
                assert self.config.pac_delta is not None
                delta_dim = self.config.pac_delta / float(desc_dim)
                desc_scales_out = np.array(
                    [
                        _exact_pac_split_conformal_quantile(desc_res[:, j], self.config.alpha, delta_dim)
                        for j in range(desc_dim)
                    ],
                    dtype=np.float64,
                )
            else:
                desc_scales_out = np.array(
                    [
                        _exact_split_conformal_quantile(desc_res[:, j], self.config.alpha)
                        for j in range(desc_dim)
                    ],
                    dtype=np.float64,
                )
            desc_scales_out.setflags(write=False)
            desc_floors_out.setflags(write=False)

        table = MondrianTable(
            horizon=horizon,
            alpha=self.config.alpha,
            num_strata=num_strata,
            bin_edges=resolved_bin_edges,
            scales=scales,
            stratum_counts=counts,
            spread_floor=resolved_spread_floor,
            u_max=u_max,
            value_ref_scale=max(val_ref, 1e-8),
            state_delta_ref_scale=max(dyn_ref, 1e-8),
            dyn_rmse_threshold=dyn_thresh,
            cal_scores=cal_scores,
            cal_dyn_errs=sorted_dyn_errs,
            cal_dyn_errs_by_stratum=cal_dyn_errs_by_stratum,
            dyn_rmse_thresholds_by_stratum=dyn_rmse_thresholds_by_stratum,
            step_dyn_rmse_threshold=step_dyn_thresh,
            cal_dyn_median=cal_dyn_median,
            stratum_dyn_medians=stratum_dyn_medians,
            stratum_dyn_q80s=stratum_dyn_q80s,
            desc_scales=desc_scales_out,
            desc_spread_floors=desc_floors_out,
        )
        self._tables[horizon] = table
        return table

    def conformal_p_value(
        self,
        horizon: int,
        pred_return: float,
        td_residual: float,
        raw_spread: float,
        dyn_rmse: float | None = None,
    ) -> float | None:
        """Compute Bonferroni-valid conformal p-value from split-cal scores and/or dynamics errors."""
        table = self.get_table(horizon)
        pred_f = float(pred_return)
        td_f = float(td_residual)
        spread_f = float(raw_spread)
        if not (math.isfinite(pred_f) and math.isfinite(td_f) and math.isfinite(spread_f)):
            raise ValueError("pred_return, td_residual, and raw_spread must be finite.")
        if td_f < 0.0 or spread_f < 0.0:
            raise ValueError("td_residual and raw_spread must be non-negative.")

        p_td: float | None = None
        if table.cal_scores is not None:
            stratum = table._stratum_for_scalar(pred_f)
            ref_scores = table.cal_scores[stratum]
            m_g = ref_scores.size
            if m_g > 0:
                score = td_f / max(spread_f, table.spread_floor)
                idx = int(np.searchsorted(ref_scores, score, side="left"))
                p_td = float((1 + (m_g - idx)) / (m_g + 1))

        p_dyn: float | None = None
        ref_dyn_errs = table.dyn_errs_for_pred(pred_f)
        if dyn_rmse is not None and ref_dyn_errs is not None:
            dyn_f = float(dyn_rmse)
            if not math.isfinite(dyn_f) or dyn_f < 0.0:
                raise ValueError(f"dyn_rmse must be finite and non-negative; got {dyn_rmse}.")
            m_dyn = ref_dyn_errs.size
            if m_dyn > 0:
                idx = int(np.searchsorted(ref_dyn_errs, dyn_f, side="left"))
                p_dyn = float((1 + (m_dyn - idx)) / (m_dyn + 1))

        if p_td is None and p_dyn is None:
            return None
        if p_td is not None and p_dyn is not None:
            return float(min(1.0, 2.0 * min(p_td, p_dyn)))
        return p_td if p_td is not None else p_dyn

    def conformal_dyn_p_value(
        self,
        horizon: int,
        pred_return: float,
        dyn_rmse: float,
    ) -> float | None:
        """Compute policy-invariant split-conformal p-value using dynamics RMSE only."""
        table = self.get_table(horizon)
        pred_f = float(pred_return)
        dyn_f = float(dyn_rmse)
        if not (math.isfinite(pred_f) and math.isfinite(dyn_f)) or dyn_f < 0.0:
            raise ValueError(f"pred_return must be finite and dyn_rmse >= 0; got ({pred_return}, {dyn_rmse}).")
        ref_dyn_errs = table.dyn_errs_for_pred(pred_f)
        if ref_dyn_errs is None or ref_dyn_errs.size == 0:
            return None
        m_dyn = ref_dyn_errs.size
        idx = int(np.searchsorted(ref_dyn_errs, dyn_f, side="left"))
        return float((1 + (m_dyn - idx)) / (m_dyn + 1))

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
        if source not in {"state_delta", "max", "rms"}:
            raise ValueError("source must be 'value', 'state_delta', 'max', or 'rms'.")
        if state_delta_spreads is None:
            raise ValueError(
                f"state_delta_spreads is required when source={source!r}; got None."
            )
        dyn = _as_1d_float(state_delta_spreads, "state_delta_spreads")
        _check_same_length(val, dyn)
        if source == "state_delta":
            return dyn
        table = self.get_table(horizon)
        if source == "rms":
            return np.hypot(val / table.value_ref_scale, dyn / table.state_delta_ref_scale)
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

    def scale_descriptor(self, horizon: int, raw_desc_spreads: ArrayLike) -> FloatArray:
        return self.get_table(horizon).scale_descriptor(raw_desc_spreads)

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

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibrator config and all fitted horizon tables to pure JSON-safe primitives."""
        return {
            "config": asdict(self.config),
            "tables": {str(h): table.to_dict() for h, table in sorted(self._tables.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MondrianEnsembleCalibrator:
        """Reconstruct a MondrianEnsembleCalibrator from ``to_dict()`` with zero torch dependency."""
        cfg_data = data.get("config", {})
        if not isinstance(cfg_data, Mapping):
            raise ValueError("calibrator 'config' must be a mapping.")
        cal = cls(ConformalConfig(**dict(cfg_data)))
        tables_raw = data.get("tables", {})
        if not isinstance(tables_raw, Mapping):
            raise ValueError("calibrator 'tables' must be a mapping.")
        for h_key, t_data in tables_raw.items():
            if not isinstance(t_data, Mapping):
                raise ValueError(f"table entry for horizon {h_key!r} must be a mapping.")
            table = MondrianTable.from_dict(t_data)
            cal._tables[int(h_key)] = table
        return cal
