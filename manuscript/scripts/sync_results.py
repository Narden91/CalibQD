"""Synchronize verified CalibQD JSON outputs into LaTeX macros, tables, pgfplots data, and audit JSON.

Reads strictly from repository JSON files without fabricating numbers:
  - Single-init validation: outputs/walker2d_validation/{results,benchmark_spot_check}.json
  - Multi-seed 5-task sweeps: outputs/benchmarks_heldout/{walker2d,hopper,halfcheetah,pen,ant}/results.json
  - Controlled ablations: outputs/ablations/{calibration_4tasks,decoupled_prior,horizon_and_beta,adapted_niche_scoring}.json
  - Causal ablations and latency profiles: outputs/ablations_heldout/

Statistical reporting follows the locked Q1 (Springer Machine Learning / TMLR) specification:
  - Exact 2^S paired sign-flip permutation p-values for S <= 12 (2^6 = 64 -> p_min = 0.03125);
    100,000-resample Phipson-Smyth sign-flip p-values (seed=42) for pooled N > 12 blocks.
  - Primary confirmatory family (Holm-Bonferroni, alpha=0.05, m=9): pooled N=24 task-seed blocks
    on BC-normalized shifted return, BC-normalized nominal return, and shifted latency (ms/step)
    comparing CalibQD against bc_base, direct_takeover, and soda_mpc_style.
  - Per-task aggregate inference (exact 2^S p + BH-FDR q, m=12) and exploratory per-cell family
    (exact 2^S p + BH-FDR q across all shifted cells per comparator).
  - Percentile bootstrap 95% CIs (2,000 resamples, seed=42), paired Student-t 95% CIs, paired
    Hedges' g_z (J(S-1) = 1 - 3/(4(S-1)-1)), paired Probability of Improvement (PoI), IQM,
    median [IQR], persistent-only vs all-shifts separation, LOCO/LOSO sensitivity bounds, and
    between-seed vs within-seed episode SDs.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VAL_JSON = ROOT / "outputs" / "walker2d_validation" / "results.json"
DEFAULT_SPOT_JSON = ROOT / "outputs" / "walker2d_validation" / "benchmark_spot_check.json"
DEFAULT_MULTISEED_DIR = ROOT / "outputs" / "benchmarks_heldout"
DEFAULT_ABLATIONS_DIR = ROOT / "outputs" / "ablations"
DEFAULT_CAUSAL_DIR = ROOT / "outputs" / "ablations_heldout"
DEFAULT_GEN_DIR = ROOT / "manuscript" / "generated"
DEFAULT_FIG_DIR = ROOT / "manuscript" / "figures"

BOOTSTRAP_RESAMPLES = 2000
POOLED_PERM_RESAMPLES = 100_000
DEFAULT_SEED = 42
EXACT_SIGN_FLIP_MAX_N = 12
PENDING_TEX = r"\textcolor{palCoralDark}{\texttt{[PENDING]}}"

TASK_ORDER: tuple[str, ...] = ("walker2d", "hopper", "halfcheetah", "pen", "ant")
TASK_META: dict[str, dict[str, str]] = {
    "walker2d": {"label": r"\texttt{Walker2d-v5}", "short": "Walker2d", "role": "Tuned", "episodes": "3,022"},
    "hopper": {"label": r"\texttt{Hopper-v5}", "short": "Hopper", "role": "Transfer", "episodes": "4,365"},
    "halfcheetah": {"label": r"\texttt{HalfCheetah-v5}", "short": "HalfCheetah", "role": "Transfer", "episodes": "3,000"},
    "pen": {"label": r"\texttt{AdroitHandPen-v2}", "short": "Pen", "role": "Transfer", "episodes": "3,736"},
    "ant": {"label": r"\texttt{Ant-v5}", "short": "Ant", "role": "Redundant", "episodes": "3,000"},
}

CORE_METHOD_ORDER: tuple[str, ...] = (
    "bc_base",
    "calibqd",
    "direct_takeover",
    "unadapted_oos_mppi",
    "multi_policy_router",
    "always_on_mpc",
    "soda_mpc_style",
    "always_on_ra_mppi",
)
METHOD_ORDER: tuple[str, ...] = (
    "bc_base",
    "calibqd",
    "direct_takeover",
    "unadapted_oos_mppi",
    "multi_policy_router",
    "mpr_matched",
    "calibqd_distilled",
    "calibqd_coupled_ridge",
    "calibqd_online_sgd",
    "td3bc",
    "calibqd_td3bc",
    "always_on_mpc",
    "soda_mpc_style",
    "sp_mppi_closed_loop",
    "always_on_ra_mppi",
)
PRIMARY_COMPARATORS: tuple[str, ...] = ("bc_base", "direct_takeover", "soda_mpc_style")

METHOD_LABELS: dict[str, str] = {
    "bc_base": r"Nominal BC ($\pi_{\text{nom}}$)",
    "calibqd": r"\textbf{CalibQD (ours)}",
    "direct_takeover": "Direct Takeover",
    "unadapted_oos_mppi": r"Unadapted 3-Tier$^\dagger$",
    "multi_policy_router": r"Multi-Policy Router$^\ddagger$",
    "always_on_mpc": "Always-On MPC",
    "soda_mpc_style": r"Spread-Penalized MPPI$^\S$",
    "sp_mppi_closed_loop": r"SP-MPPI (stride 1)",
    "always_on_ra_mppi": r"Always-On RA-MPPI$^\parallel$",
    "mpr_matched": "MPR-matched (explicit bank)",
    "calibqd_distilled": "CalibQD (distilled actor)",
    "calibqd_coupled_ridge": "CalibQD + Coupled Ridge",
    "calibqd_online_sgd": "CalibQD + OnlineSGD",
    "td3bc": "TD3+BC (offline RL)",
    "calibqd_td3bc": "CalibQD + TD3+BC",
}

METHOD_SHORT: dict[str, str] = {
    "bc_base": "BC",
    "calibqd": "CalibQD",
    "direct_takeover": "DT",
    "unadapted_oos_mppi": "U-MPPI",
    "multi_policy_router": "MPR",
    "mpr_matched": "MPR-m",
    "calibqd_distilled": "CQD-dist",
    "calibqd_coupled_ridge": "CQD-CR",
    "calibqd_online_sgd": "CQD-SGD",
    "td3bc": "TD3+BC",
    "calibqd_td3bc": "CQD-TD3",
    "always_on_mpc": "AO-MPC",
    "soda_mpc_style": "SP-MPPI",
    "sp_mppi_closed_loop": "SP-MPPI-s1",
    "always_on_ra_mppi": "AO-RA",
}

PERT_LABELS: dict[str, str] = {
    "nominal": "Nominal",
    "mass_0.5x": r"Mass $0.5\times$",
    "mass_0.75x": r"Mass $0.75\times$",
    "mass_1.25x": r"Mass $1.25\times$",
    "mass_1.5x": r"Mass $1.5\times$",
    "mass_2.0x": r"Mass $2.0\times$",
    "actuator_0.7x": r"Actuator $0.7\times$",
    "actuator_0.80x": r"Actuator $0.80\times$",
    "friction_0.5x": r"Friction $0.5\times$",
    "friction_0.70x": r"Friction $0.70\times$",
    "right_leg_weak_0.2x": r"Right leg $0.2\times$",
    "knee_locked_0.0x": r"Knee $0.0\times$ (zero-torque)",
    "sudden_mass_2.0x_t150": r"Sudden mass $2.0\times$ ($t{=}150$)",
    "sudden_right_leg_weak_t150": r"Sudden right leg $0.2\times$ ($t{=}150$)",
    "foot_weak_0.2x": r"Foot $0.2\times$",
    "leg_locked_0.0x": r"Leg $0.0\times$ (zero-torque)",
    "sudden_foot_weak_t150": r"Sudden foot $0.2\times$ ($t{=}150$)",
    "front_leg_weak_0.2x": r"Front leg $0.2\times$",
    "sudden_mass_2.0x_t40": r"Sudden mass $2.0\times$ ($t{=}40$)",
    "sudden_friction_0.5x_t40": r"Sudden friction $0.5\times$ ($t{=}40$)",
    "leg1_weak_0.2x": r"Leg 1 $0.2\times$",
    "leg1_locked_0.0x": r"Leg 1 $0.0\times$ (zero-torque)",
    "sudden_leg1_locked_t150": r"Sudden leg 1 $0.0\times$ ($t{=}150$)",
    "sudden_mass_1.5x_t150": r"Sudden mass $1.5\times$ ($t{=}150$)",
    "mass_1.5x_act_0.7x": r"Mass $1.5\times$, Act.\ $0.7\times$",
}

SINGLE_INIT_SHIFT_ORDER: tuple[str, ...] = (
    "mass_0.5x",
    "mass_1.5x",
    "mass_2.0x",
    "actuator_0.7x",
    "friction_0.5x",
    "right_leg_weak_0.2x",
    "knee_locked_0.0x",
    "sudden_mass_2.0x_t150",
    "sudden_right_leg_weak_t150",
)

# Verified held-out test stratum counts (n=151) for walker2d_validation/results.json.
SINGLE_INIT_STRATUM_COUNTS: dict[str, int] = {"0": 42, "1": 40, "2": 34, "3": 35}


# ---------------------------------------------------------------------------
# Pure statistical primitives
# ---------------------------------------------------------------------------


def scan_nonfinite(obj: Any, path: str = "$") -> list[str]:
    """Return JSON paths of any NaN or Inf values found recursively."""
    issues: list[str] = []
    if isinstance(obj, bool):
        return issues
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            issues.append(f"{path}={obj}")
        return issues
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            issues.extend(scan_nonfinite(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            issues.extend(scan_nonfinite(v, f"{path}[{idx}]"))
    return issues


def sanitize_json(obj: Any) -> Any:
    """Convert numpy types cleanly and ensure strict finite JSON serialization."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson binomial confidence interval."""
    if n <= 0:
        raise ValueError(f"n must be positive; got {n}.")
    if not 0 <= k <= n:
        raise ValueError(f"k must lie in [0, {n}]; got {k}.")
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def percentile_bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI matching src/calibqd/metrics.py:bootstrap_ci."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("percentile_bootstrap_ci requires non-empty finite values.")
    mean = float(np.mean(arr))
    if arr.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    chunk_size = max(1, min(n_resamples, 5_000_000 // arr.size))
    boot_means = np.empty(n_resamples, dtype=np.float64)
    offset = 0
    while offset < n_resamples:
        take = min(chunk_size, n_resamples - offset)
        indices = rng.integers(0, arr.size, size=(take, arr.size))
        boot_means[offset : offset + take] = arr[indices].mean(axis=1)
        offset += take
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean, lo, hi


def task_stratified_bootstrap_ci(
    task_arrays: Sequence[np.ndarray],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, float]:
    """Task-stratified percentile bootstrap CI resampling seeds within each fixed task."""
    arrays = [np.asarray(a, dtype=np.float64) for a in task_arrays if np.asarray(a).size > 0]
    if not arrays:
        raise ValueError("task_stratified_bootstrap_ci requires at least one non-empty task array.")
    mean = float(np.mean([float(np.mean(a)) for a in arrays]))
    rng = np.random.default_rng(seed)
    boot_means = np.zeros(n_resamples, dtype=np.float64)
    for arr in arrays:
        if arr.size == 1:
            boot_means += float(arr[0]) / len(arrays)
        else:
            idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
            boot_means += arr[idx].mean(axis=1) / len(arrays)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean, lo, hi


def stouffer_meta_z(task_diffs: Sequence[np.ndarray]) -> dict[str, float | None]:
    """Equal-task-weight Stouffer-Z meta-analysis combining per-task paired t-statistics."""
    z_vals: list[float] = []
    for arr in task_diffs:
        d = np.asarray(arr, dtype=np.float64)
        if d.size < 2:
            continue
        sd = float(np.std(d, ddof=1))
        mean_d = float(np.mean(d))
        if sd <= 1e-15:
            if abs(mean_d) <= 1e-15:
                z_vals.append(0.0)
            else:
                z_cap = float(stats.norm.isf(1e-15))
                z_vals.append(z_cap if mean_d > 0.0 else -z_cap)
            continue
        t_stat = float(mean_d / (sd / math.sqrt(d.size)))
        df = d.size - 1
        # Map exact Student-t CDF tail to standard normal Z preserving sign.
        p_one = float(stats.t.sf(abs(t_stat), df))
        p_clip = min(max(p_one, 1e-15), 0.5)
        z_mag = float(stats.norm.isf(p_clip))
        z_vals.append(z_mag if t_stat >= 0.0 else -z_mag)
    if not z_vals:
        return {"stouffer_z": None, "stouffer_p_two_sided": None, "num_tasks": 0}
    z_comb = float(sum(z_vals) / math.sqrt(len(z_vals)))
    p_comb = float(2.0 * stats.norm.sf(abs(z_comb)))
    return {"stouffer_z": z_comb, "stouffer_p_two_sided": p_comb, "num_tasks": len(z_vals)}


def student_t_ci(values: Sequence[float] | np.ndarray, alpha: float = 0.05) -> tuple[float, float, float]:
    """Two-sided Student-t (1 - alpha) confidence interval for the mean."""
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if arr.size < 2:
        return mean, mean, mean
    sd = float(np.std(arr, ddof=1))
    if sd == 0.0:
        return mean, mean, mean
    half = float(stats.t.ppf(1.0 - alpha / 2.0, df=arr.size - 1) * sd / math.sqrt(arr.size))
    return mean, mean - half, mean + half


def interquartile_mean(values: Sequence[float] | np.ndarray) -> float:
    """Interquartile mean (25% trimmed mean, matching rliable)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("interquartile_mean requires non-empty values.")
    return float(stats.trim_mean(arr, proportiontocut=0.25))


def median_iqr(values: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    """Return (median, q25, q75)."""
    arr = np.asarray(values, dtype=np.float64)
    q25, med, q75 = np.quantile(arr, [0.25, 0.50, 0.75])
    return float(med), float(q25), float(q75)


def paired_sign_flip_pvalue(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    mc_resamples: int = POOLED_PERM_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> tuple[float, str]:
    """Two-sided paired sign-flip permutation p-value.

    Enumerates all 2^n sign vectors exactly when n <= 12 (zero Monte Carlo jitter);
    uses Phipson-Smyth (1 + hits) / (mc_resamples + 1) when n > 12.
    """
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.size != arr_b.size or arr_a.size == 0:
        raise ValueError(f"Mismatched or empty paired arrays: {arr_a.size} vs {arr_b.size}.")
    diffs = arr_a - arr_b
    n = diffs.size
    if np.all(np.abs(diffs) <= 1e-15):
        return 1.0, "exact" if n <= EXACT_SIGN_FLIP_MAX_N else f"mc_{mc_resamples}"

    obs = abs(float(np.mean(diffs)))
    threshold = obs * (1.0 - 1e-12)
    if n <= EXACT_SIGN_FLIP_MAX_N:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
        perm_stats = np.abs((signs * diffs[None, :]).mean(axis=1))
        hits = int(np.sum(perm_stats >= threshold))
        return float(hits / (1 << n)), "exact"

    rng = np.random.default_rng(seed)
    chunk_size = max(1, min(mc_resamples, 5_000_000 // n))
    hits = 0
    done = 0
    while done < mc_resamples:
        take = min(chunk_size, mc_resamples - done)
        signs = rng.integers(0, 2, size=(take, n), dtype=np.int8) * 2 - 1
        perm_stats = np.abs((signs * diffs[None, :]).mean(axis=1))
        hits += int(np.sum(perm_stats >= threshold))
        done += take
    return float((1 + hits) / (mc_resamples + 1)), f"mc_{mc_resamples}"


def paired_hedges_gz(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float | None:
    """Small-sample bias-corrected paired Hedges' g_z = J(n-1) * mean(d) / sd(d).

    Returns 0.0 when mean(d) == sd(d) == 0, and None when sd(d) == 0 with non-zero mean(d).
    """
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = diffs.size
    mean_d = float(np.mean(diffs))
    if n <= 2:
        return 0.0 if (n >= 1 and abs(mean_d) <= 1e-15) else None
    sd_d = float(np.std(diffs, ddof=1))
    if sd_d <= 1e-15:
        return 0.0 if abs(mean_d) <= 1e-15 else None
    df = n - 1
    j_corr = 1.0 - 3.0 / (4.0 * df - 1.0)
    return float(j_corr * mean_d / sd_d)


def paired_poi(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    tie_tol: float = 1e-9,
    lower_is_better: bool = False,
) -> float:
    """Paired Probability of Improvement: P_hat(a better than b) + 0.5 * P_hat(a == b)."""
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if lower_is_better:
        diffs = -diffs
    wins = int(np.sum(diffs > tie_tol))
    ties = int(np.sum(np.abs(diffs) <= tie_tol))
    return float((wins + 0.5 * ties) / diffs.size)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(p_values[idx])
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return adjusted


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> list[float]:
    """Step-up Benjamini-Hochberg FDR q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    q_vals = [0.0] * m
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = (m / (rank + 1)) * float(p_values[idx])
        running_min = min(running_min, val)
        q_vals[idx] = min(1.0, running_min)
    return q_vals


def summarize_sample(values: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Compute point estimates, CIs, dispersion, IQM, median [IQR], and min-max."""
    arr = np.asarray(values, dtype=np.float64)
    mean_b, boot_lo, boot_hi = percentile_bootstrap_ci(arr)
    _, t_lo, t_hi = student_t_ci(arr)
    med, q25, q75 = median_iqr(arr)
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return {
        "n": int(arr.size),
        "mean": mean_b,
        "sd": sd,
        "boot_ci95": [boot_lo, boot_hi],
        "t_ci95": [t_lo, t_hi],
        "iqm": interquartile_mean(arr),
        "median": med,
        "iqr": [q25, q75],
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def summarize_paired_comparison(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    tie_band: float = 1.0,
    lower_is_better: bool = False,
    mc_resamples: int = POOLED_PERM_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute paired difference summary, CIs, Hedges' g_z, paired PoI, W/T/L, and sign-flip p-value."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diffs = arr_a - arr_b
    mean_d, boot_lo, boot_hi = percentile_bootstrap_ci(diffs, seed=seed)
    _, t_lo, t_hi = student_t_ci(diffs)
    p_val, p_mode = paired_sign_flip_pvalue(arr_a, arr_b, mc_resamples=mc_resamples, seed=seed)
    base_mean = float(np.mean(arr_b))
    rel_pct = None if abs(base_mean) <= 1e-9 else float(mean_d / abs(base_mean) * 100.0)
    signed = -diffs if lower_is_better else diffs
    wins = int(np.sum(signed > tie_band))
    losses = int(np.sum(signed < -tie_band))
    ties = int(diffs.size - wins - losses)
    return {
        "n": int(diffs.size),
        "mean_a": float(np.mean(arr_a)),
        "mean_b": base_mean,
        "mean_diff": mean_d,
        "sd_diff": float(np.std(diffs, ddof=1)) if diffs.size >= 2 else 0.0,
        "boot_ci95": [boot_lo, boot_hi],
        "t_ci95": [t_lo, t_hi],
        "rel_pct": rel_pct,
        "hedges_gz": paired_hedges_gz(arr_a, arr_b),
        "poi": paired_poi(arr_a, arr_b, lower_is_better=lower_is_better),
        "p_value": p_val,
        "p_mode": p_mode,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _fmt(x: float, decimals: int = 1, comma: bool = True) -> str:
    if x < 0:
        body = f"{abs(x):,.{decimals}f}" if comma else f"{abs(x):.{decimals}f}"
        return f"$-{body}$"
    return f"{x:,.{decimals}f}" if comma else f"{x:.{decimals}f}"


def _fmt_signed(x: float, decimals: int = 1, comma: bool = True) -> str:
    body = f"{abs(x):,.{decimals}f}" if comma else f"{abs(x):.{decimals}f}"
    # Avoid printing signed zero like -0.00 when rounding a tiny non-zero CI bound.
    if abs(x) > 1e-12 and float(body.replace(",", "")) == 0.0:
        ext_dec = decimals + 1
        body = f"{abs(x):,.{ext_dec}f}" if comma else f"{abs(x):.{ext_dec}f}"
    if x > 0:
        return f"$+{body}$"
    if x < 0:
        return f"$-{body}$"
    return body


def _fmt_math_num(x: float, decimals: int = 1) -> str:
    """Format number for use inside math mode with brace-protected thousands commas."""
    return f"{x:,.{decimals}f}".replace(",", "{,}")


def _fmt_signed_math(x: float, decimals: int = 1, comma: bool = True) -> str:
    """Format signed number for use INSIDE an existing math expression (no surrounding $)."""
    body = f"{abs(x):,.{decimals}f}" if comma else f"{abs(x):.{decimals}f}"
    if x > 0:
        return f"+{body}"
    if x < 0:
        return f"-{body}"
    return body
def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return r"$<0.0001$"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.4f}" if p < 0.05 else f"{p:.3f}"


def _fmt_gz(gz: float | None) -> str:
    if gz is None:
        return "const"
    return _fmt_signed(gz, decimals=2, comma=False)


def _pert_label(name: str) -> str:
    return PERT_LABELS.get(name, r"\texttt{" + name.replace("_", r"\_") + "}")


def _is_sudden(pert_name: str) -> bool:
    return pert_name.startswith("sudden_")


def _mean(vals: Sequence[float]) -> float:
    return float(sum(vals) / max(len(vals), 1))


# ---------------------------------------------------------------------------
# Section 1: Single-initialization validation sync (backward-compatible)
# ---------------------------------------------------------------------------


def sync_single_init_validation(
    val_json: Path,
    spot_json: Path,
    gen_dir: Path,
    fig_dir: Path,
) -> dict[str, Any]:
    """Generate single-init Walker2d macros, Tables 1-4, and Figures 2-3 .dat files."""
    val_root = json.loads(val_json.read_text(encoding="utf-8"))
    spot = json.loads(spot_json.read_text(encoding="utf-8"))
    w2d = val_root["tasks"]["walker2d"]
    spot_m = spot["methods"]
    rms_eval = w2d["offline_test_eval"]["rms"]

    # Verify exact stratum counts match saved coverage ratios.
    n_test = int(rms_eval["num_samples"])
    stratum_counts = rms_eval.get("mondrian_stratum_counts") or SINGLE_INIT_STRATUM_COUNTS
    if sum(int(v) for v in stratum_counts.values()) != n_test:
        raise ValueError(f"Stratum counts {stratum_counts} do not sum to num_samples={n_test}.")

    # Exact Clopper-Pearson intervals per signal.
    signal_cis: dict[str, dict[str, Any]] = {}
    for sig in ("value", "state_delta", "max", "rms"):
        ev = w2d["offline_test_eval"][sig]
        k_ov = round(ev["mondrian_overall_coverage"] * n_test)
        ov_lo, ov_hi = clopper_pearson_ci(k_ov, n_test)
        per_stratum: dict[str, dict[str, float]] = {}
        worst_g = min(ev["mondrian_stratum_coverage"], key=lambda g: ev["mondrian_stratum_coverage"][g])
        for g_key in ("0", "1", "2", "3"):
            ng = int(stratum_counts[g_key])
            cov_g = float(ev["mondrian_stratum_coverage"][g_key])
            kg = round(cov_g * ng)
            if abs(kg / ng - cov_g) > 1e-9:
                raise ValueError(f"Stratum {g_key} count mismatch for {sig}: {kg}/{ng} vs {cov_g}.")
            lo_g, hi_g = clopper_pearson_ci(kg, ng)
            per_stratum[g_key] = {"k": kg, "n": ng, "cov": cov_g, "ci_lo": lo_g, "ci_hi": hi_g}
        signal_cis[sig] = {
            "overall": {"k": k_ov, "n": n_test, "cov": ev["mondrian_overall_coverage"], "ci_lo": ov_lo, "ci_hi": ov_hi},
            "worst_stratum_key": worst_g,
            "worst_stratum": per_stratum[worst_g],
            "strata": per_stratum,
        }

    k_raw = round(rms_eval["raw_1sigma_coverage"] * n_test)
    raw_lo, raw_hi = clopper_pearson_ci(k_raw, n_test)

    bc_nom = w2d["bc_base_nominal"]["mean_return"]
    bc_sh = w2d["bc_base_shifted"]["mean_return"]
    cq_nom = w2d["full_calibqd_nominal"]["mean_return"]
    cq_nom_ms = w2d["full_calibqd_nominal"]["mean_step_ms"]
    cq_nom_s2 = w2d["full_calibqd_nominal"]["s2_rate"] * 100.0
    cq_sh = w2d["full_calibqd_shifted"]["mean_return"]
    cq_sh_ms = w2d["full_calibqd_shifted"]["mean_step_ms"]
    cq_sh_s2 = w2d["full_calibqd_shifted"]["s2_rate"] * 100.0
    dt_sh = w2d["direct_takeover_shifted"]["mean_return"]
    dt_sh_ms = w2d["direct_takeover_shifted"]["mean_step_ms"]
    dt_sh_s2 = w2d["direct_takeover_shifted"]["s2_rate"] * 100.0
    ra_ret = w2d["ra_mppi_severe"]["mean_return"]
    ra_ms = w2d["ra_mppi_severe"]["mean_step_ms"]
    un_ret = w2d["unadapted_mppi_severe"]["mean_return"]
    ra_gain_pct = w2d["ra_mppi_relative_gain"] * 100.0
    gap_red_pct = w2d["elite_gap_reduction"] * 100.0
    nom_parity_pct = cq_nom / bc_nom * 100.0

    spot_methods = tuple(m for m in CORE_METHOD_ORDER if m in spot_m)
    spot_sh_means = {
        m: _mean([spot_m[m][p]["mean_return"] for p in SINGLE_INIT_SHIFT_ORDER]) for m in spot_methods
    }
    spot_ex2x_order = [p for p in SINGLE_INIT_SHIFT_ORDER if p != "mass_2.0x"]
    spot_ex2x_means = {
        m: _mean([spot_m[m][p]["mean_return"] for p in spot_ex2x_order]) for m in spot_methods
    }
    spot_sh_ms = {m: _mean([spot_m[m][p]["mean_step_ms"] for p in SINGLE_INIT_SHIFT_ORDER]) for m in spot_methods}
    spot_sh_s2 = {
        m: _mean([spot_m[m][p]["s2_rate"] for p in SINGLE_INIT_SHIFT_ORDER]) * 100.0 for m in spot_methods
    }

    # Table: Single-init validation summary (tab:validation-go).
    ws = signal_cis["rms"]["worst_stratum"]
    cq_nom_eps = ", ".join(_fmt_math_num(x, 1) for x in w2d["full_calibqd_nominal"]["episode_returns"])
    cq_sh_eps = ", ".join(f"{x:.1f}" for x in w2d["full_calibqd_shifted"]["episode_returns"])
    dt_sh_eps = ", ".join(f"{x:.1f}" for x in w2d["direct_takeover_shifted"]["episode_returns"])
    ra_ep5 = w2d["ra_mppi_severe"]["episode_returns"][4]
    un_ep5 = w2d["unadapted_mppi_severe"]["episode_returns"][4]

    tab_val = rf"""\begin{{table}}[!htbp]
\centering
\caption{{Single-seed diagnostic checks on \texttt{{Walker2d-v5}} ({w2d['num_episodes']['train']:,} train, {w2d['num_episodes']['cal']:,} calibration, {w2d['num_episodes']['test']:,} test episodes). T3: Tier~3 (System~2); BC: Nominal BC; DT: Direct Takeover; MSE: mean squared error.}}
\label{{tab:validation-go}}
\footnotesize
\renewcommand{{\arraystretch}}{{0.98}}
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{@{{}}>{{\raggedright\arraybackslash}}p{{3.45cm}}>{{\raggedright\arraybackslash}}p{{3.65cm}}>{{\raggedright\arraybackslash}}p{{7.1cm}}@{{}}}}
\toprule
Check & Target & Measured Outcome (Single Seed) \\
\midrule
Stratum cov.\ ($w{{=}}5$) & $\min_g \widehat{{\mathrm{{cov}}}}_g \ge 0.89$ & ${ws['cov']:.3f}$ (${ws['k']}/{ws['n']}$, 95\% CI $[{ws['ci_lo']:.3f}, {ws['ci_hi']:.3f}]$); overall ${rms_eval['mondrian_overall_coverage']:.3f}$; pooled raw $1\sigma$: ${rms_eval['raw_1sigma_coverage']:.3f}$ ($68.3\%$ target) \\
Error ranking & Probe Spearman $\rho \ge 0.72$ & ${w2d['combined_probe_spearman_rho']['rms']:.4f}$ (normalized $L_2$ quadrature; exceeds max, state-delta, value) \\
Grid fill ($H{{=}}25$) & Fill $\ge 0.25$ & ${w2d['qd_penalized_fill']:.3f}$ (${w2d['qd_penalized_elites']}/100$ cells; distillation val.\ MSE ${w2d['distill_final_val_mse']:.4f}$) \\
Elite gap cut & Gap reduction $\ge 35\%$ & ${gap_red_pct:.1f}\%$ (${w2d['unpenalized_elite_discounted_gap']:.1f} \to {w2d['penalized_elite_discounted_gap']:.1f}$ discounted gap vs.\ unpenalized search) \\
Shifted backup cells & $\ge 3$ cells beat top-1 by $\ge 15\%$ & ${w2d['shifted_winning_niches']}$ cells beat nominal top-1 (${w2d['nominal_top1_shifted_return']:.1f}$) on $1.5\times$ mass, $0.7\times$ act. \\
Severe RA-MPPI ($n{{=}}5$) & Gain $\ge 15\%$, $\le 25$\,ms/step & $+{ra_gain_pct:.1f}\%$ (${ra_ret:.1f}$ vs.\ ${un_ret:.1f}$ Unadapted DT; ${ra_ms:.2f}$\,ms; driven by ep.\ 5: ${ra_ep5:.1f}$ vs.\ ${un_ep5:.1f}$) \\
\midrule
End-to-end nominal ($n{{=}}3$) & Parity with BC (${_fmt_math_num(bc_nom, 1)}$) & ${_fmt_math_num(cq_nom, 1)}$ (${nom_parity_pct:.2f}\%$ parity; eps.\ ${cq_nom_eps}$; ${cq_nom_ms:.2f}$\,ms; ${cq_nom_s2:.2f}\%$ T3) \\
End-to-end shifted ($n{{=}}3$) & Compare vs.\ BC (${bc_sh:.1f}$) \& DT (${dt_sh:.1f}$) & CalibQD ${cq_sh:.1f}$ (${cq_sh_eps}$; ${cq_sh_ms:.2f}$\,ms, ${cq_sh_s2:.1f}\%$ T3) vs.\ DT (${dt_sh_eps}$; ${dt_sh_ms:.2f}$\,ms, ${dt_sh_s2:.1f}\%$ T3) \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    (gen_dir / "tab_validation.tex").write_text(tab_val, encoding="utf-8")

    # Table: Short-horizon uncertainty comparison (tab:uncertainty-ablation).
    src_labels = [
        ("value", r"Value spread ($u_{\text{val}}$)"),
        ("state_delta", r"State-delta ($u_{\text{dyn}}$)"),
        ("max", r"Normalized max ($L_\infty$)"),
        ("rms", r"\textbf{Norm.\ $L_2$ quad.\ ($u_{\text{quad}}$)}"),
    ]
    best_v = max(w2d["val_spearman_rho"][k] for k, _ in src_labels)
    best_t = max(w2d["offline_test_eval"][k]["spearman_rho"][k] for k, _ in src_labels)
    best_p = max(w2d["combined_probe_spearman_rho"][k] for k, _ in src_labels)
    best_ov = max(w2d["offline_test_eval"][k]["mondrian_overall_coverage"] for k, _ in src_labels)
    best_mn = max(w2d["offline_test_eval"][k]["mondrian_min_stratum_coverage"] for k, _ in src_labels)
    best_bd = min(w2d["offline_test_eval"][k]["mean_calibrated_bound"] for k, _ in src_labels)

    def _bold_if(val_str: str, cond: bool) -> str:
        return f"\\textbf{{{val_str}}}" if cond else val_str

    rows_u: list[str] = []
    for key, lbl in src_labels:
        ev = w2d["offline_test_eval"][key]
        ci = signal_cis[key]
        vr = w2d["val_spearman_rho"][key]
        tr = ev["spearman_rho"][key]
        pr = w2d["combined_probe_spearman_rho"][key]
        ov = ev["mondrian_overall_coverage"]
        mn = ev["mondrian_min_stratum_coverage"]
        bd = ev["mean_calibrated_bound"]
        ov_pct = _bold_if(f"{ov * 100.0:.1f}\\%", abs(ov - best_ov) <= 1e-9)
        mn_pct = _bold_if(f"{mn * 100.0:.1f}\\%", abs(mn - best_mn) <= 1e-9)
        rows_u.append(
            f"{lbl} & {_bold_if(f'{vr:.4f}', abs(vr - best_v) <= 1e-9)} "
            f"& {_bold_if(f'{tr:.4f}', abs(tr - best_t) <= 1e-9)} "
            f"& {_bold_if(f'{pr:.4f}', abs(pr - best_p) <= 1e-9)} "
            f"& {ov_pct} [{ci['overall']['ci_lo'] * 100.0:.1f}, {ci['overall']['ci_hi'] * 100.0:.1f}] "
            f"& {mn_pct} [{ci['worst_stratum']['ci_lo'] * 100.0:.1f}, {ci['worst_stratum']['ci_hi'] * 100.0:.1f}] "
            f"& {_bold_if(f'{bd:.2f}', abs(bd - best_bd) <= 1e-9)} \\\\"
        )

    tab_unc = (
        "\\begin{table}[!htbp]\n"
        "\\centering\n"
        f"\\caption{{Short-horizon ($w{{=}}5$) uncertainty signals on \\texttt{{Walker2d-v5}} under Mondrian PAC calibration ($\\alpha{{=}}0.10$, $\\delta_{{\\text{{PAC}}}}{{=}}0.10$, $G{{=}}4$, $n{{=}}{n_test}$; pooled raw $1\\sigma$ coverage ${rms_eval['raw_1sigma_coverage'] * 100.0:.1f}\\%$ [${raw_lo * 100.0:.1f}\\%, {raw_hi * 100.0:.1f}\\%$] against $68.3\\%$ Gaussian target). Coverage brackets give exact $95\\%$ Clopper--Pearson CIs; bold marks best per column.}}\n"
        "\\label{tab:uncertainty-ablation}\n"
        "\\footnotesize\n"
        "\\renewcommand{\\arraystretch}{0.98}\n"
        "\\setlength{\\tabcolsep}{2.4pt}\n"
        "\\begin{tabular}{@{}lcccccc@{}}\n"
        "\\toprule\n"
        "Uncertainty Signal & Val $\\rho$ & Test $\\rho$ & Probe $\\rho$ & Overall Cov.\\ (95\\% CI) & Worst Stratum (95\\% CI) & Bound \\\\\n"
        "\\midrule\n"
        + "\n".join(rows_u)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    (gen_dir / "tab_uncertainty.tex").write_text(tab_unc, encoding="utf-8")

    # Table: Single-init 8-controller summary (tab:ten-condition-summary).
    best_nom = max(spot_m[m]["nominal"]["mean_return"] for m in spot_methods)
    best_nom_ms = min(spot_m[m]["nominal"]["mean_step_ms"] for m in spot_methods)
    best_sh = max(spot_sh_means.values())
    best_ex2x = max(spot_ex2x_means.values())
    best_sh_ms = min(spot_sh_ms.values())
    best_sh_s2 = min(spot_sh_s2.values())

    wtl_vs_bc: dict[str, tuple[int, int, int]] = {}
    for m in spot_methods:
        if m == "bc_base":
            continue
        wins = ties = losses = 0
        for p in SINGLE_INIT_SHIFT_ORDER:
            diff = spot_m[m][p]["mean_return"] - spot_m["bc_base"][p]["mean_return"]
            if diff > 1.0:
                wins += 1
            elif diff < -1.0:
                losses += 1
            else:
                ties += 1
        wtl_vs_bc[m] = (wins, ties, losses)
    best_wins = max(v[0] for v in wtl_vs_bc.values())

    sum_rows: list[str] = []
    for m in spot_methods:
        nom = spot_m[m]["nominal"]["mean_return"]
        nom_ms = spot_m[m]["nominal"]["mean_step_ms"]
        sh_m = spot_sh_means[m]
        ex2x = spot_ex2x_means[m]
        s_ms = spot_sh_ms[m]
        s_s2 = spot_sh_s2[m]
        if m == "bc_base":
            wtl_str = "---"
        else:
            wins, ties, losses = wtl_vs_bc[m]
            wtl_str = _bold_if(f"{wins}/{ties}/{losses}", wins == best_wins)
        sum_rows.append(
            f"{METHOD_LABELS[m]} "
            f"& {_bold_if(f'{nom:,.1f}', abs(nom - best_nom) <= 0.05)} "
            f"& {_bold_if(f'{nom_ms:.1f}', abs(nom_ms - best_nom_ms) <= 0.05)} "
            f"& {_bold_if(f'{sh_m:.1f}', abs(sh_m - best_sh) <= 0.05)} "
            f"& {_bold_if(f'{ex2x:.1f}', abs(ex2x - best_ex2x) <= 0.05)} "
            f"& {wtl_str} "
            f"& {_bold_if(f'{s_ms:.1f}', abs(s_ms - best_sh_ms) <= 0.05)} "
            f"& {_bold_if(f'{s_s2:.1f}\\%', abs(s_s2 - best_sh_s2) <= 0.05)} \\\\"
        )

    tab_spot = (
        "\\begin{table}[!htbp]\n"
        "\\centering\n"
        "\\caption{Eight controllers on \\texttt{Walker2d-v5} across nominal walking and nine perturbations (single initialization, $n{=}2$ episodes per condition; unweighted nine-shift means; RTX~5080 wall-clock ms/step; T3: Tier~3 / System~2 usage). Bold marks the best value per column across all eight controllers.}\n"
        "\\label{tab:ten-condition-summary}\n"
        "\\footnotesize\n"
        "\\renewcommand{\\arraystretch}{0.98}\n"
        "\\setlength{\\tabcolsep}{3.6pt}\n"
        "\\begin{tabular}{@{}lrrrrrrr@{}}\n"
        "\\toprule\n"
        "Controller & Nom. & Nom. & 9-Shift & 8-Shift & W/T/L & Shift & Shift \\\\\n"
        " & Ret. & (ms) & Mean & ex.\\ $2\\times$M & vs.\\ BC & (ms) & T3 \\\\\n"
        "\\midrule\n"
        + "\n".join(sum_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\vspace{3pt}\n"
        "\\parbox{\\textwidth}{\\scriptsize Baseline notes (\\Cref{sec:methods-eval}): $^\\dagger$Retains backup switching with adaptation off (conflating stale $V_{\\text{nom}}$ and unadapted MPPI). $^\\ddagger$Omits \\Cref{eq:horizon-norm}, cell-$0$ $\\pi_{\\text{nom}}$ parity, fast-surprise, single-window severe-dynamics/extreme-TD triggers, adapted post-switch TD checks, and reactive Tier~3 initialization. $^\\S$Raw-spread-penalized MPPI (ensemble-spread penalty, without SODA-MPC's conformal ellipsoids or reachability fallback). $^\\parallel$Updates residual adapter on $97.2\\%$ of nominal steps. 8-Shift ex.\\ $2\\times$M excludes $2.0\\times$ mass; W/T/L vs.\\ BC counts wins/ties/losses across the nine perturbations (tie: $|\\Delta| \\le 1.0$).}\n"
        "\\end{table}\n"
    )
    (gen_dir / "tab_spot_check.tex").write_text(tab_spot, encoding="utf-8")

    # Table: Single-init 10-condition per-condition returns (tab:ten-condition-returns).
    det_rows: list[str] = []
    for p in ("nominal", *SINGLE_INIT_SHIFT_ORDER):
        vals = [spot_m[m][p]["mean_return"] for m in spot_methods]
        best = max(vals)
        cells: list[str] = []
        for v in vals:
            s = f"$-{abs(v):.0f}$" if v < 0 else (f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.0f}")
            cells.append(f"\\textbf{{{s}}}" if abs(v - best) <= 0.5 else s)
        lbl = _pert_label(p)
        if p in ("mass_1.5x", "actuator_0.7x"):
            lbl += "$^a$"
        elif _is_sudden(p):
            lbl += "$^b$"
        det_rows.append(f"{lbl} & " + " & ".join(cells) + " \\\\")

    tab_detail = (
        "\\begin{table}[!htbp]\n"
        "\\centering\n"
        "\\caption{Per-condition mean episode returns across all ten \\texttt{Walker2d-v5} physics conditions (single seed, $n{=}2$ episodes per condition, rounded to nearest integer). Bold marks the highest return per row; column abbreviations match \\Cref{fig:pareto-shifts} and superscripts match \\Cref{tab:ten-condition-summary}.}\n"
        "\\label{tab:ten-condition-returns}\n"
        "\\footnotesize\n"
        "\\renewcommand{\\arraystretch}{0.98}\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}lrrrrrrrr@{}}\n"
        "\\toprule\n"
        "Condition & BC & CalibQD & DT & U-MPPI$^\\dagger$ & MPR$^\\ddagger$ & AO-MPC & SP-MPPI$^\\S$ & AO-RA$^\\parallel$ \\\\\n"
        "\\midrule\n"
        + "\n".join(det_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\vspace{3pt}\n"
        "\\parbox{\\textwidth}{\\scriptsize $^a$Bimodal $n{=}2$ splits for always-on planners (one surviving episode near $394$--$409$, one early fall near $28$). $^b$Full-episode return including about $850$--$900$ nominal points accumulated before the $t{=}150$ fault.}\n"
        "\\end{table}\n"
    )
    (gen_dir / "tab_spot_detail.tex").write_text(tab_detail, encoding="utf-8")

    # Unified pgfplots .dat files directly in fig_dir (consumed by fig_calibration.tex & fig_pareto_shifts.tex).
    cov_lines = ["stratum mondrian_cov ci_minus ci_plus"]
    for idx, g_key in enumerate(("0", "1", "2", "3"), start=1):
        sc = signal_cis["rms"]["strata"][g_key]
        cov_pct = sc["cov"] * 100.0
        ci_minus = (sc["cov"] - sc["ci_lo"]) * 100.0
        ci_plus = (sc["ci_hi"] - sc["cov"]) * 100.0
        cov_lines.append(f"{idx} {cov_pct:.2f} {ci_minus:.2f} {ci_plus:.2f}")
    (fig_dir / "plot_stratum_cov.dat").write_text("\n".join(cov_lines) + "\n", encoding="utf-8")

    rho_lines = ["idx signal val_rho test_rho probe_rho"]
    for idx, (k, lbl) in enumerate(
        (("value", "Value"), ("state_delta", "StateDelta"), ("max", "Max"), ("rms", "L2")), start=1
    ):
        vr = w2d["val_spearman_rho"][k]
        tr = w2d["offline_test_eval"][k]["spearman_rho"][k]
        pr = w2d["combined_probe_spearman_rho"][k]
        rho_lines.append(f"{idx} {lbl} {vr:.4f} {tr:.4f} {pr:.4f}")
    (fig_dir / "plot_rho.dat").write_text("\n".join(rho_lines) + "\n", encoding="utf-8")

    # Group id: 0 = fast baseline, 1 = calibqd, 2 = always-on MPPI (enables data-driven scatter in fig_pareto_shifts.tex).
    pareto_lines = ["method short_label shift_ms nom_ret shift_mean s2_pct grp"]
    for m in spot_methods:
        grp = 1 if m == "calibqd" else (2 if m in ("always_on_mpc", "soda_mpc_style", "always_on_ra_mppi") else 0)
        pareto_lines.append(
            f"{m} {METHOD_SHORT[m]} {spot_sh_ms[m]:.2f} {spot_m[m]['nominal']['mean_return']:.1f} "
            f"{spot_sh_means[m]:.1f} {spot_sh_s2[m]:.1f} {grp}"
        )
    (fig_dir / "plot_pareto.dat").write_text("\n".join(pareto_lines) + "\n", encoding="utf-8")

    bar_perts = (
        ("mass_0.5x", "Mass0.5x"),
        ("mass_1.5x", "Mass1.5x"),
        ("mass_2.0x", "Mass2x"),
        ("friction_0.5x", "Fric0.5x"),
        ("right_leg_weak_0.2x", "Leg0.2x"),
        ("knee_locked_0.0x", "KneeLock"),
    )
    bar_lines = ["idx cond bc calibqd dt mpr soda"]
    for idx, (pk, plbl) in enumerate(bar_perts, start=1):
        bar_lines.append(
            f"{idx} {plbl} "
            f"{spot_m['bc_base'][pk]['mean_return']:.1f} "
            f"{spot_m['calibqd'][pk]['mean_return']:.1f} "
            f"{spot_m['direct_takeover'][pk]['mean_return']:.1f} "
            f"{spot_m['multi_policy_router'][pk]['mean_return']:.1f} "
            f"{spot_m['soda_mpc_style'][pk]['mean_return']:.1f}"
        )
    (fig_dir / "plot_shifts.dat").write_text("\n".join(bar_lines) + "\n", encoding="utf-8")

    return {
        "n_test": n_test,
        "raw_1sigma_ci95": [raw_lo, raw_hi],
        "signal_cis": signal_cis,
        "spot_shift_means": spot_sh_means,
        "spot_ex2x_means": spot_ex2x_means,
        "spot_shift_ms": spot_sh_ms,
        "spot_shift_s2_pct": spot_sh_s2,
        "spot_wtl_vs_bc": {k: list(v) for k, v in wtl_vs_bc.items()},
    }


# ---------------------------------------------------------------------------
# Section 2: Multi-seed 4-task benchmark sync & Q1 statistical inference
# ---------------------------------------------------------------------------


def _load_archive_elite_counts(task_dir: Path, seeds: Sequence[int]) -> dict[str, Any] | None:
    """Read per-seed evolved archive elite counts from saved checkpoints/seed_{s}/archive_meta.json."""
    counts: list[int] = []
    for s in seeds:
        meta_path = task_dir / "checkpoints" / f"seed_{s}" / "archive_meta.json"
        if not meta_path.is_file():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        n_el = meta.get("num_elites")
        if n_el is None and isinstance(meta.get("metadata"), Mapping):
            n_el = meta["metadata"].get("num_elites")
        if n_el is None:
            return None
        counts.append(int(n_el))
    if not counts:
        return None
    return {
        "counts": counts,
        "mean": float(np.mean(counts)),
        "min": int(min(counts)),
        "max": int(max(counts)),
    }


def _analyze_task_multiseed(task_key: str, raw: dict[str, Any], task_dir: Path | None = None) -> dict[str, Any]:
    """Deterministically compute all per-seed, per-condition, and task-aggregate stats."""
    seed_runs: list[dict[str, Any]] = sorted(raw["seed_runs"], key=lambda r: int(r["seed"]))
    seeds = [int(r["seed"]) for r in seed_runs]
    n_seeds = len(seeds)

    methods = [m for m in METHOD_ORDER if all(m in r["methods"] for r in seed_runs)]
    all_perts = sorted(seed_runs[0]["methods"]["calibqd"].keys())
    shift_perts = [p for p in all_perts if p != "nominal"]
    persistent_perts = [p for p in shift_perts if not _is_sudden(p)]
    sudden_perts = [p for p in shift_perts if _is_sudden(p)]

    # BC nominal scale for cross-task normalization and 1% tie band.
    bc_nom_seed_means = np.array([r["methods"]["bc_base"]["nominal"]["mean_return"] for r in seed_runs], dtype=np.float64)
    bc_nom_mean = float(np.mean(bc_nom_seed_means))
    norm_denom = max(bc_nom_mean, 1.0)
    rel_tie_band = max(1.0, 0.01 * abs(bc_nom_mean))
    crash_thresh = 0.10 * bc_nom_mean if bc_nom_mean > 0 else -1e9

    # Per-condition, per-method summaries + paired tests vs CalibQD.
    per_condition: dict[str, dict[str, Any]] = {}
    for p in all_perts:
        per_condition[p] = {}
        cq_vals = np.array([r["methods"]["calibqd"][p]["mean_return"] for r in seed_runs], dtype=np.float64)
        for m in methods:
            runs_pm = [r["methods"][m][p] for r in seed_runs]
            vals = np.array([x["mean_return"] for x in runs_pm], dtype=np.float64)
            within_sds = np.array([x.get("std_return", 0.0) for x in runs_pm], dtype=np.float64)
            lat = np.array([x["mean_step_ms"] for x in runs_pm], dtype=np.float64)
            act_lat = np.array([x.get("mean_act_ms", x["mean_step_ms"]) for x in runs_pm], dtype=np.float64)
            obs_lat = np.array([x.get("mean_observe_ms", 0.0) for x in runs_pm], dtype=np.float64)
            s2 = np.array([x["s2_rate"] for x in runs_pm], dtype=np.float64)
            sw = np.array([x.get("niche_switch_rate", 0.0) for x in runs_pm], dtype=np.float64)
            pf_vals_raw = [x.get("mean_post_fault_return") for x in runs_pm]
            pf_summary = (
                summarize_sample(np.asarray(pf_vals_raw, dtype=np.float64))
                if all(v is not None for v in pf_vals_raw) and len(pf_vals_raw) > 0
                else None
            )
            all_eps = [float(ep) for x in runs_pm for ep in x.get("episode_returns", [])]
            crash_rate = float(np.mean([ep < crash_thresh for ep in all_eps])) if all_eps else 0.0
            prem_rates = [float(x["premature_termination_rate"]) for x in runs_pm if "premature_termination_rate" in x]
            ep_lens = [float(x["mean_episode_length"]) for x in runs_pm if "mean_episode_length" in x]
            # One-way random-effects ANOVA variance decomposition (within-seed ep variance vs between-seed variance).
            ep_per_seed = max(1, len(runs_pm[0].get("episode_returns", [])))
            ms_within = float(np.mean(within_sds**2))
            ms_between = float(np.var(vals, ddof=1) * ep_per_seed) if n_seeds >= 2 else 0.0
            var_between = max(0.0, (ms_between - ms_within) / ep_per_seed)
            icc_seed = float(var_between / (var_between + ms_within)) if (var_between + ms_within) > 1e-12 else 0.0
            entry = summarize_sample(vals)
            entry.update(
                {
                    "per_seed": [float(v) for v in vals],
                    "within_seed_ep_sd_mean": float(np.mean(within_sds)),
                    "within_seed_ep_sd_rms": float(np.sqrt(ms_within)),
                    "anova_between_seed_sd": float(math.sqrt(var_between)),
                    "anova_icc_seed": icc_seed,
                    "early_crash_rate": crash_rate,
                    "low_return_failure_rate": crash_rate,
                    "premature_termination_rate": float(np.mean(prem_rates)) if prem_rates else None,
                    "mean_episode_length": float(np.mean(ep_lens)) if ep_lens else None,
                    "step_ms_mean": float(np.mean(lat)),
                    "step_ms_sd": float(np.std(lat, ddof=1)) if n_seeds >= 2 else 0.0,
                    "act_ms_mean": float(np.mean(act_lat)),
                    "observe_ms_mean": float(np.mean(obs_lat)),
                    "post_fault": pf_summary,
                    "s2_rate_mean": float(np.mean(s2)),
                    "niche_switch_rate_mean": float(np.mean(sw)),
                    "vs_calibqd": None
                    if m == "calibqd"
                    else summarize_paired_comparison(cq_vals, vals, tie_band=rel_tie_band),
                }
            )
            per_condition[p][m] = entry

    # Per-seed task aggregates (seed is the strict unit of inference).
    task_methods: dict[str, dict[str, Any]] = {}
    seed_series: dict[str, dict[str, np.ndarray]] = {}
    # BC shifted persistent scale for equal-weight shift-scale cross-task normalization.
    bc_pers_seed_means = np.array(
        [_mean([r["methods"]["bc_base"][p]["mean_return"] for p in persistent_perts]) for r in seed_runs],
        dtype=np.float64,
    )
    shift_bc_denom = max(abs(float(np.mean(bc_pers_seed_means))), 1.0)
    for m in methods:
        nom_s = np.array([r["methods"][m]["nominal"]["mean_return"] for r in seed_runs], dtype=np.float64)
        all_sh_s = np.array(
            [_mean([r["methods"][m][p]["mean_return"] for p in shift_perts]) for r in seed_runs], dtype=np.float64
        )
        all_sh_iqm_s = np.array(
            [interquartile_mean([r["methods"][m][p]["mean_return"] for p in shift_perts]) for r in seed_runs],
            dtype=np.float64,
        )
        pers_sh_s = np.array(
            [_mean([r["methods"][m][p]["mean_return"] for p in persistent_perts]) for r in seed_runs], dtype=np.float64
        )
        sud_sh_s = (
            np.array(
                [_mean([r["methods"][m][p]["mean_return"] for p in sudden_perts]) for r in seed_runs], dtype=np.float64
            )
            if sudden_perts
            else np.zeros(n_seeds, dtype=np.float64)
        )
        has_sud_pf = bool(sudden_perts) and all(
            r["methods"][m][p].get("mean_post_fault_return") is not None
            for r in seed_runs
            for p in sudden_perts
        )
        sud_pf_s = (
            np.array(
                [
                    _mean([float(r["methods"][m][p]["mean_post_fault_return"]) for p in sudden_perts])
                    for r in seed_runs
                ],
                dtype=np.float64,
            )
            if has_sud_pf
            else None
        )
        lat_nom_s = np.array([r["methods"][m]["nominal"]["mean_step_ms"] for r in seed_runs], dtype=np.float64)
        lat_sh_s = np.array(
            [_mean([r["methods"][m][p]["mean_step_ms"] for p in shift_perts]) for r in seed_runs], dtype=np.float64
        )
        act_lat_sh_s = np.array(
            [
                _mean([r["methods"][m][p].get("mean_act_ms", r["methods"][m][p]["mean_step_ms"]) for p in shift_perts])
                for r in seed_runs
            ],
            dtype=np.float64,
        )
        obs_lat_sh_s = np.array(
            [_mean([r["methods"][m][p].get("mean_observe_ms", 0.0) for p in shift_perts]) for r in seed_runs],
            dtype=np.float64,
        )
        s2_nom_s = np.array([r["methods"][m]["nominal"]["s2_rate"] for r in seed_runs], dtype=np.float64)
        s2_sh_s = np.array(
            [_mean([r["methods"][m][p]["s2_rate"] for p in shift_perts]) for r in seed_runs], dtype=np.float64
        )
        sw_nom_s = np.array(
            [r["methods"][m]["nominal"].get("niche_switch_rate", 0.0) for r in seed_runs], dtype=np.float64
        )
        sw_sh_s = np.array(
            [_mean([r["methods"][m][p].get("niche_switch_rate", 0.0) for p in shift_perts]) for r in seed_runs],
            dtype=np.float64,
        )

        # Leave-one-condition-out (LOCO) over shift conditions using seed-mean condition scores.
        cond_means = {p: per_condition[p][m]["mean"] for p in shift_perts}
        loco_map = {
            drop_p: _mean([cond_means[p] for p in shift_perts if p != drop_p])
            for drop_p in shift_perts
        }
        loco_min_p = min(loco_map, key=lambda k: loco_map[k])
        loco_max_p = max(loco_map, key=lambda k: loco_map[k])

        # Leave-one-seed-out (LOSO) over seeds.
        loso_vals = (
            [float(np.mean(np.delete(all_sh_s, i))) for i in range(n_seeds)] if n_seeds >= 2 else [float(all_sh_s[0])]
        )

        # Shift-mean excluding extreme outlier (highest |cond_mean - median|).
        med_cond = float(np.median(list(cond_means.values())))
        outlier_p = max(shift_perts, key=lambda p: abs(cond_means[p] - med_cond))
        ex_outlier_mean = loco_map[outlier_p]

        # W/T/L across shift conditions vs bc_base and vs direct_takeover.
        def _wtl_against(method_name: str, ref_method: str, tol: float) -> list[int]:
            wins = ties = losses = 0
            for p in shift_perts:
                diff = per_condition[p][method_name]["mean"] - per_condition[p][ref_method]["mean"]
                if diff > tol:
                    wins += 1
                elif diff < -tol:
                    losses += 1
                else:
                    ties += 1
            return [wins, ties, losses]

        seed_series[m] = {
            "nominal": nom_s,
            "all_shift_mean": all_sh_s,
            "all_shift_iqm": all_sh_iqm_s,
            "persistent_shift_mean": pers_sh_s,
            "sudden_shift_mean": sud_sh_s,
            "nominal_norm": nom_s / norm_denom,
            "all_shift_mean_norm": all_sh_s / norm_denom,
            "all_shift_iqm_norm": all_sh_iqm_s / norm_denom,
            "persistent_shift_mean_norm": pers_sh_s / norm_denom,
            "persistent_shift_mean_shift_bc_norm": pers_sh_s / shift_bc_denom,
            "sudden_post_fault_norm": (sud_pf_s / norm_denom) if sud_pf_s is not None else None,
            "shift_latency_ms": lat_sh_s,
            "shift_act_latency_ms": act_lat_sh_s,
            "shift_observe_latency_ms": obs_lat_sh_s,
            "nominal_latency_ms": lat_nom_s,
        }

        within_sh_sd = _mean([per_condition[p][m]["within_seed_ep_sd_mean"] for p in shift_perts])
        task_methods[m] = {
            "nominal": summarize_sample(nom_s),
            "nominal_parity_pct": float(np.mean(nom_s) / norm_denom * 100.0),
            "all_shift_mean": summarize_sample(all_sh_s),
            "all_shift_iqm": summarize_sample(all_sh_iqm_s),
            "persistent_shift_mean": summarize_sample(pers_sh_s),
            "sudden_shift_mean": summarize_sample(sud_sh_s) if sudden_perts else None,
            "sudden_post_fault_mean": summarize_sample(sud_pf_s) if sud_pf_s is not None else None,
            "all_shift_mean_norm": summarize_sample(all_sh_s / norm_denom),
            "persistent_shift_mean_norm": summarize_sample(pers_sh_s / norm_denom),
            "within_seed_ep_sd_shift_mean": within_sh_sd,
            "nominal_latency_ms": summarize_sample(lat_nom_s),
            "shift_latency_ms": summarize_sample(lat_sh_s),
            "shift_act_latency_ms": summarize_sample(act_lat_sh_s),
            "shift_observe_latency_ms": summarize_sample(obs_lat_sh_s),
            "nominal_s2_pct": float(np.mean(s2_nom_s) * 100.0),
            "shift_s2_pct": float(np.mean(s2_sh_s) * 100.0),
            "nominal_switch_pct": float(np.mean(sw_nom_s) * 100.0),
            "shift_switch_pct": float(np.mean(sw_sh_s) * 100.0),
            "loco": {
                "min": loco_map[loco_min_p],
                "min_dropped": loco_min_p,
                "max": loco_map[loco_max_p],
                "max_dropped": loco_max_p,
                "ex_outlier_mean": ex_outlier_mean,
                "outlier_dropped": outlier_p,
                "ex_mass_2.0x": loco_map.get("mass_2.0x"),
            },
            "loso": {"min": min(loso_vals), "max": max(loso_vals)},
            "wtl_vs_bc_1pct": _wtl_against(m, "bc_base", rel_tie_band),
            "wtl_vs_bc_abs1": _wtl_against(m, "bc_base", 1.0),
            "wtl_vs_dt_1pct": _wtl_against(m, "direct_takeover", rel_tie_band) if "direct_takeover" in methods else None,
        }

    # Task-level paired comparisons: CalibQD vs each baseline.
    task_comparisons: dict[str, dict[str, Any]] = {}
    for comp in methods:
        if comp == "calibqd":
            continue
        task_comparisons[comp] = {
            "all_shift_mean": summarize_paired_comparison(
                seed_series["calibqd"]["all_shift_mean"], seed_series[comp]["all_shift_mean"], tie_band=rel_tie_band
            ),
            "persistent_shift_mean": summarize_paired_comparison(
                seed_series["calibqd"]["persistent_shift_mean"],
                seed_series[comp]["persistent_shift_mean"],
                tie_band=rel_tie_band,
            ),
            "nominal": summarize_paired_comparison(
                seed_series["calibqd"]["nominal"], seed_series[comp]["nominal"], tie_band=rel_tie_band
            ),
            "shift_latency_ms": summarize_paired_comparison(
                seed_series["calibqd"]["shift_latency_ms"],
                seed_series[comp]["shift_latency_ms"],
                tie_band=0.05,
                lower_is_better=True,
            ),
        }

    archive_elites = _load_archive_elite_counts(task_dir, seeds) if task_dir is not None else None
    ep_rets_0 = seed_runs[0]["methods"]["bc_base"]["nominal"].get("episode_returns")
    eval_episodes = len(ep_rets_0) if isinstance(ep_rets_0, list) and ep_rets_0 else 3
    return {
        "task": task_key,
        "seeds": seeds,
        "n_seeds": n_seeds,
        "eval_episodes": eval_episodes,
        "archive_elites": archive_elites,
        "bc_nom_mean": bc_nom_mean,
        "norm_denom": norm_denom,
        "rel_tie_band": rel_tie_band,
        "shift_perts": shift_perts,
        "persistent_perts": persistent_perts,
        "sudden_perts": sudden_perts,
        "methods": task_methods,
        "comparisons": task_comparisons,
        "per_condition": per_condition,
        "_seed_series": seed_series,
    }


def _compute_cross_task_families(task_analyses: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute the 3 locked multiplicity families from #5/#6/#8."""
    avail_tasks = [t for t in TASK_ORDER if t in task_analyses]
    if not avail_tasks:
        return {"primary_confirmatory": [], "robustness_pooled": [], "per_task_fdr": {}, "exploratory_cell_fdr": {}}

    # 1. Primary confirmatory family: m=9 (3 endpoints x 3 primary comparators), Holm-Bonferroni.
    primary_endpoints = (
        ("persistent_shift_mean_norm", "Persistent-shift return (BC-norm.)"),
        ("nominal_norm", "Nominal return (BC-norm.)"),
        ("shift_latency_ms", "Shifted latency (ms/step)"),
    )
    robustness_endpoints = (
        ("all_shift_mean_norm", "All-shift return (BC-norm.)"),
        ("all_shift_iqm_norm", "All-shift IQM (BC-norm.)"),
        ("persistent_shift_mean_shift_bc_norm", "Persistent-shift return (shifted-BC-norm., equal-scale)"),
    )

    def _run_pooled_block(endpoints: tuple[tuple[str, str], ...]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for ep_key, ep_label in endpoints:
            is_lat = "latency" in ep_key
            tie_b = 0.05 if is_lat else 0.01
            for comp in PRIMARY_COMPARATORS:
                a_blocks: list[float] = []
                b_blocks: list[float] = []
                per_task_diffs: list[np.ndarray] = []
                for t in avail_tasks:
                    ss = task_analyses[t]["_seed_series"]
                    if comp not in ss or ep_key not in ss["calibqd"] or ep_key not in ss[comp]:
                        continue
                    a_t = ss["calibqd"][ep_key]
                    b_t = ss[comp][ep_key]
                    a_blocks.extend(a_t.tolist())
                    b_blocks.extend(b_t.tolist())
                    per_task_diffs.append(a_t - b_t)
                if not a_blocks:
                    continue
                stat = summarize_paired_comparison(
                    np.asarray(a_blocks, dtype=np.float64),
                    np.asarray(b_blocks, dtype=np.float64),
                    tie_band=tie_b,
                    lower_is_better=is_lat,
                    mc_resamples=POOLED_PERM_RESAMPLES,
                    seed=DEFAULT_SEED,
                )
                strat_mean, strat_lo, strat_hi = task_stratified_bootstrap_ci(
                    per_task_diffs, n_resamples=BOOTSTRAP_RESAMPLES, seed=DEFAULT_SEED
                )
                stat["task_stratified_boot_ci95"] = [strat_lo, strat_hi]
                stat["task_stratified_mean"] = strat_mean
                stat["equal_task_stouffer"] = stouffer_meta_z(per_task_diffs)
                rows.append({"endpoint": ep_key, "endpoint_label": ep_label, "comparator": comp, **stat})
        return rows

    primary_rows = _run_pooled_block(primary_endpoints)
    holm_ps = holm_bonferroni([r["p_value"] for r in primary_rows])
    for row, hp in zip(primary_rows, holm_ps, strict=True):
        row["p_holm"] = hp

    robust_rows = _run_pooled_block(robustness_endpoints)
    robust_holm = holm_bonferroni([r["p_value"] for r in robust_rows])
    for row, hp in zip(robust_rows, robust_holm, strict=True):
        row["p_holm"] = hp

    # 2. Per-task aggregate BH-FDR family (m = len(avail_tasks) * 3 = 12 per metric).
    per_task_fdr: dict[str, list[dict[str, Any]]] = {}
    for metric in ("all_shift_mean", "persistent_shift_mean", "nominal", "shift_latency_ms"):
        entries: list[dict[str, Any]] = []
        for t in avail_tasks:
            for comp in PRIMARY_COMPARATORS:
                if comp not in task_analyses[t]["comparisons"]:
                    continue
                comp_stat = task_analyses[t]["comparisons"][comp][metric]
                entries.append({"task": t, "comparator": comp, **comp_stat})
        qs = benjamini_hochberg_fdr([e["p_value"] for e in entries])
        for e, q in zip(entries, qs, strict=True):
            e["q_bh"] = q
        per_task_fdr[metric] = entries

    # 3. Exploratory per-cell BH-FDR family (per comparator across all shifted cells; nominal separate).
    exploratory_shift: dict[str, list[dict[str, Any]]] = {}
    exploratory_nom: dict[str, list[dict[str, Any]]] = {}
    all_comps = [m for m in METHOD_ORDER if m != "calibqd"]
    for comp in all_comps:
        sh_cells: list[dict[str, Any]] = []
        nom_cells: list[dict[str, Any]] = []
        for t in avail_tasks:
            pc = task_analyses[t]["per_condition"]
            for p in task_analyses[t]["shift_perts"]:
                if comp in pc[p] and pc[p][comp]["vs_calibqd"] is not None:
                    sh_cells.append({"task": t, "condition": p, **pc[p][comp]["vs_calibqd"]})
            if comp in pc["nominal"] and pc["nominal"][comp]["vs_calibqd"] is not None:
                nom_cells.append({"task": t, "condition": "nominal", **pc["nominal"][comp]["vs_calibqd"]})
        for bucket in (sh_cells, nom_cells):
            qs = benjamini_hochberg_fdr([c["p_value"] for c in bucket])
            for c, q in zip(bucket, qs, strict=True):
                c["q_bh"] = q
        exploratory_shift[comp] = sh_cells
        exploratory_nom[comp] = nom_cells

    # 4. Leave-one-task-out (LOTO) pooled sensitivity bounds + max single-task contribution share.
    loto_pooled: dict[str, dict[str, Any]] = {}
    if len(avail_tasks) >= 2:
        for ep_key in ("persistent_shift_mean_norm", "all_shift_mean_norm", "nominal_norm", "shift_latency_ms"):
            is_lat = "latency" in ep_key
            tie_b = 0.05 if is_lat else 0.01
            loto_pooled[ep_key] = {}
            for comp in PRIMARY_COMPARATORS:
                per_drop: dict[str, dict[str, Any]] = {}
                per_task_mean_diff: dict[str, float] = {}
                for drop_t in avail_tasks:
                    ss_drop = task_analyses[drop_t]["_seed_series"]
                    if comp in ss_drop:
                        per_task_mean_diff[drop_t] = float(
                            np.mean(ss_drop["calibqd"][ep_key] - ss_drop[comp][ep_key])
                        )
                    a_b: list[float] = []
                    b_b: list[float] = []
                    for t in avail_tasks:
                        if t == drop_t:
                            continue
                        ss = task_analyses[t]["_seed_series"]
                        if comp not in ss:
                            continue
                        a_b.extend(ss["calibqd"][ep_key].tolist())
                        b_b.extend(ss[comp][ep_key].tolist())
                    if a_b:
                        st_drop = summarize_paired_comparison(
                            np.asarray(a_b, dtype=np.float64),
                            np.asarray(b_b, dtype=np.float64),
                            tie_band=tie_b,
                            lower_is_better=is_lat,
                            mc_resamples=20_000,
                            seed=DEFAULT_SEED,
                        )
                        per_drop[drop_t] = {
                            "mean_diff": st_drop["mean_diff"],
                            "p_value": st_drop["p_value"],
                            "poi": st_drop["poi"],
                        }
                if per_drop:
                    deltas = [v["mean_diff"] for v in per_drop.values()]
                    pos_sum = sum(abs(v) for v in per_task_mean_diff.values())
                    max_share = (
                        max(abs(v) for v in per_task_mean_diff.values()) / pos_sum
                        if pos_sum > 1e-12
                        else 0.0
                    )
                    loto_pooled[ep_key][comp] = {
                        "min_diff": float(min(deltas)),
                        "max_diff": float(max(deltas)),
                        "max_single_task_share": float(max_share),
                        "per_task_mean_diff": per_task_mean_diff,
                        "by_dropped_task": per_drop,
                    }

    return {
        "primary_confirmatory": primary_rows,
        "robustness_pooled": robust_rows,
        "per_task_fdr": per_task_fdr,
        "exploratory_cell_fdr": {"shifted": exploratory_shift, "nominal": exploratory_nom},
        "loto_pooled": loto_pooled,
    }


def _write_multiseed_tables_and_plots(
    task_analyses: dict[str, dict[str, Any]],
    families: dict[str, Any],
    gen_dir: Path,
    fig_dir: Path,
) -> list[str]:
    """Write all multi-seed LaTeX tables and pgfplots .dat files; return list of pending tasks."""
    pending_tasks = [t for t in TASK_ORDER if t not in task_analyses]

    # --- Table A: Cross-task multi-seed summary (tab:multiseed-summary) ---
    ms_rows: list[str] = []
    for t in TASK_ORDER:
        meta = TASK_META[t]
        if t not in task_analyses:
            ms_rows.append(
                f"{meta['label']} & {meta['role']} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & "
                f"{PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} \\\\"
            )
            continue
        ta = task_analyses[t]
        cq = ta["methods"]["calibqd"]
        bc = ta["methods"]["bc_base"]
        dt = ta["methods"]["direct_takeover"]
        soda = ta["methods"]["soda_mpc_style"]
        nom_lo, nom_hi = cq["nominal"]["boot_ci95"]
        pers_lo, pers_hi = cq["persistent_shift_mean"]["boot_ci95"]
        ae = ta.get("archive_elites")
        elites_str = f"{ae['mean']:.1f} [{ae['min']}--{ae['max']}]" if ae else "---"
        pf_cq = cq.get("sudden_post_fault_mean")
        pf_bc = bc.get("sudden_post_fault_mean")
        pf_dt = dt.get("sudden_post_fault_mean")
        if pf_cq and pf_bc and pf_dt:
            pf_str = f"{_fmt(pf_cq['mean'], 0)}/{_fmt(pf_bc['mean'], 0)}/{_fmt(pf_dt['mean'], 0)}"
        else:
            pf_str = "---"
        act_ms = cq.get("shift_act_latency_ms", {}).get("mean")
        obs_ms = cq.get("shift_observe_latency_ms", {}).get("mean")
        lat_str = (
            f"{cq['shift_latency_ms']['mean']:.2f} ({act_ms:.2f}+{obs_ms:.2f}; {cq['shift_s2_pct']:.1f}\\%)"
            if (act_ms is not None and obs_ms is not None and obs_ms > 0.001)
            else f"{cq['shift_latency_ms']['mean']:.2f} ({cq['shift_s2_pct']:.1f}\\%)"
        )
        ms_rows.append(
            f"{meta['label']} & {meta['role']} ($S{{=}}{ta['n_seeds']}$) "
            f"& {elites_str} "
            f"& {_fmt(cq['nominal']['mean'], 1)} [{_fmt(nom_lo, 0)}, {_fmt(nom_hi, 0)}] ({cq['nominal_parity_pct']:.1f}\\%) "
            f"& {_fmt(cq['persistent_shift_mean']['mean'], 1)} [{_fmt(pers_lo, 0)}, {_fmt(pers_hi, 0)}] "
            f"& {_fmt(dt['persistent_shift_mean']['mean'], 1)} "
            f"& {_fmt(bc['persistent_shift_mean']['mean'], 1)} "
            f"& {_fmt(soda['persistent_shift_mean']['mean'], 1)} "
            f"& {pf_str} "
            f"& {lat_str} \\\\"
        )

    ep_counts = sorted({ta.get("eval_episodes", 3) for ta in task_analyses.values()})
    ep_str = f"{ep_counts[0]}" if len(ep_counts) == 1 else "/".join(str(x) for x in ep_counts)
    seed_lists = sorted({tuple(ta["seeds"]) for ta in task_analyses.values()})
    seed_str = (
        f"seeds {seed_lists[0][0]}--{seed_lists[0][-1]}"
        if len(seed_lists) == 1 and seed_lists[0]
        else "multi-seed"
    )
    tab_ms = (
        "\\begin{table}[!htbp]\n"
        "\\centering\n"
        f"\\caption{{Multi-seed cross-task benchmark summary using one shared hyperparameter setting across four environments ({seed_str}; {ep_str} episodes per seed per condition). Elites reports mean [min--max] evolved repertoire cells out of $100$; brackets show percentile bootstrap $95\\%$ CIs over seeds ($2{{,}}000$ resamples); Pers.\\ reports primary persistent-shift returns; Post-Fault reports sudden-fault returns for $t \\ge t_{{\\text{{fault}}}}$ (CalibQD / BC / DT); Lat.\\ reports warmed end-to-end shifted latency (\\texttt{{act}}+\\texttt{{obs}} ms/step; Tier~3 usage).}}\n"
        "\\label{tab:multiseed-summary}\n"
        "\\footnotesize\n"
        "\\renewcommand{\\arraystretch}{0.98}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\setlength{\\tabcolsep}{2.6pt}\n"
        "\\begin{tabular}{@{}llcccccccc@{}}\n"
        "\\toprule\n"
        "Environment & Role & Elites & CalibQD Nom.\\ [CI] (\\%BC) & CalibQD Pers.\\ [CI] & DT Pers. & BC Pers. & SP-MPPI Pers. & Post-Fault (CQD/BC/DT) & Lat.\\ (act+obs; T3) \\\\\n"
        "\\midrule\n"
        + "\n".join(ms_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}%\n"
        "}\n"
        "\\end{table}\n"
    )
    (gen_dir / "tab_multiseed_summary.tex").write_text(tab_ms, encoding="utf-8")

    # --- Table B: Pre-specified Primary Confirmatory Family (Holm-Bonferroni, m=9) ---
    conf_rows: list[str] = []
    loto_map = families.get("loto_pooled", {})
    if not families["primary_confirmatory"]:
        conf_rows.append(
            f"{PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} \\\\"
        )
    else:
        for block_idx, rows_src in enumerate((families["primary_confirmatory"], families["robustness_pooled"])):
            if block_idx == 1 and rows_src:
                conf_rows.append(r"\midrule")
            for r in rows_src:
                is_lat = "latency" in r["endpoint"]
                dec = 2 if is_lat else 3
                b_lo, b_hi = r["boot_ci95"]
                t_lo, t_hi = r["t_ci95"]
                sig = r" \textbf{*}" if r["p_holm"] < 0.05 else ""
                loto_entry = loto_map.get(r["endpoint"], {}).get(r["comparator"])
                loto_str = (
                    f"[{_fmt_signed(loto_entry['min_diff'], dec, False)}, {_fmt_signed(loto_entry['max_diff'], dec, False)}]"
                    if loto_entry
                    else "---"
                )
                conf_rows.append(
                    f"{r['endpoint_label']} & vs.\\ {METHOD_SHORT[r['comparator']]} ($N{{=}}{r['n']}$) "
                    f"& {_fmt_signed(r['mean_diff'], dec, False)} [{_fmt_signed(b_lo, dec, False)}, {_fmt_signed(b_hi, dec, False)}] "
                    f"& [{_fmt_signed(t_lo, dec, False)}, {_fmt_signed(t_hi, dec, False)}] "
                    f"& {loto_str} "
                    f"& {_fmt_gz(r['hedges_gz'])} "
                    f"& {r['poi']:.2f} "
                    f"& {_fmt_p(r['p_value'])} / {_fmt_p(r['p_holm'])}{sig} \\\\"
                )

    tab_conf = (
        "\\begin{table}[!htbp]\n"
        "\\centering\n"
        "\\caption{Pooled cross-task paired comparisons across task-seed blocks ($N = \\sum_t S_t$; exact $2^N$ sign-flip enumeration when $N \\le 12$, otherwise $100{,}000$ paired sign-flip resamples with Phipson--Smyth $p$-values; Holm--Bonferroni adjustment across $m{=}9$ main comparisons at $\\alpha{=}0.05$; bottom block reports sensitivity checks on all-shift mean and IQM adjusted separately across $m{=}6$ tests). LOTO reports Leave-One-Task-Out pooled $\\Delta$ range. Positive $\\Delta$ favors CalibQD on returns; negative $\\Delta$ favors CalibQD on latency (ms/step); PoI reports the paired probability that CalibQD improves on the comparator. Asterisk marks $p_{\\text{Holm}} < 0.05$.}\n"
        "\\label{tab:confirmatory-tests}\n"
        "\\footnotesize\n"
        "\\renewcommand{\\arraystretch}{0.98}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\setlength{\\tabcolsep}{3.0pt}\n"
        "\\begin{tabular}{@{}llcccccc@{}}\n"
        "\\toprule\n"
        "Outcome & Comparison & Paired $\\Delta$ [Boot 95\\% CI] & Paired $t$ 95\\% CI & LOTO $\\Delta$ Range & Hedges' $g_z$ & PoI & $p$ / $p_{\\text{Holm}}$ \\\\\n"
        "\\midrule\n"
        + "\n".join(conf_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}%\n"
        "}\n"
        "\\end{table}\n"
    )
    (gen_dir / "tab_confirmatory_tests.tex").write_text(tab_conf, encoding="utf-8")

    # --- Table C: Per-task aggregate inference + LOCO/LOSO + between/within SD ---
    pt_rows: list[str] = []
    fdr_shift = {(e["task"], e["comparator"]): e for e in families["per_task_fdr"].get("all_shift_mean", [])}
    fdr_lat = {(e["task"], e["comparator"]): e for e in families["per_task_fdr"].get("shift_latency_ms", [])}
    for t in TASK_ORDER:
        meta = TASK_META[t]
        if t not in task_analyses:
            pt_rows.append(
                f"{meta['short']} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} \\\\"
            )
            continue
        ta = task_analyses[t]
        cq = ta["methods"]["calibqd"]
        for comp in PRIMARY_COMPARATORS:
            es = fdr_shift.get((t, comp))
            el = fdr_lat.get((t, comp))
            if es is None or el is None:
                continue
            loco_str = f"[{_fmt(cq['loco']['min'], 0)}, {_fmt(cq['loco']['max'], 0)}]"
            loso_str = f"[{_fmt(cq['loso']['min'], 0)}, {_fmt(cq['loso']['max'], 0)}]"
            sd_str = f"{cq['all_shift_mean']['sd']:.1f} / {cq['within_seed_ep_sd_shift_mean']:.1f}"
            pt_rows.append(
                f"{meta['short']} & vs.\\ {METHOD_SHORT[comp]} "
                f"& {_fmt_signed(es['mean_diff'], 1)} ({_fmt_gz(es['hedges_gz'])}, {es['poi']:.2f}) "
                f"& {_fmt_p(es['p_value'])} / {_fmt_p(es['q_bh'])} "
                f"& {_fmt_signed(el['mean_diff'], 1)} ({_fmt_p(el['p_value'])} / {_fmt_p(el['q_bh'])}) "
                f"& {loco_str} & {loso_str} ({sd_str}) \\\\"
            )

    loaded_seed_counts = sorted({ta["n_seeds"] for ta in task_analyses.values()})
    if len(loaded_seed_counts) == 1:
        s_cnt = loaded_seed_counts[0]
        s_desc = f"$S{{=}}{s_cnt}$ seeds; exact $2^{{{s_cnt}}}{{=}}{1 << s_cnt}$ paired sign-flip $p$-values with floor $p_{{\\min}}{{=}}{2.0 / (1 << s_cnt):.5g}$"
    else:
        s_desc = "exact $2^S$ paired sign-flip $p$-values per task"
    m_fdr = len(families["per_task_fdr"].get("all_shift_mean", [])) or 12

    tab_pt = (
        "\\begin{table}[!htbp]\n"
        "\\centering\n"
        f"\\caption{{Per-task aggregate comparisons ({s_desc} and BH-FDR $q$-values across $m{{=}}{m_fdr}$ task $\\times$ comparator tests) and sensitivity bounds. LOCO and LOSO report CalibQD shift-mean ranges when dropping any single shift condition or single seed; parentheses report CalibQD between-seed SD / mean within-seed episode SD.}}\n"
        "\\label{tab:pertask-inference}\n"
        "\\footnotesize\n"
        "\\renewcommand{\\arraystretch}{0.98}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\setlength{\\tabcolsep}{3.0pt}\n"
        "\\begin{tabular}{@{}llccccc@{}}\n"
        "\\toprule\n"
        "Task & Comparator & Shift $\\Delta$ ($g_z$, PoI) & Shift $p$ / $q_{\\text{BH}}$ & Lat.\\ $\\Delta$ ms ($p$ / $q_{\\text{BH}}$) & CalibQD LOCO & CalibQD LOSO (SD$_{b}$/SD$_{w}$) \\\\\n"
        "\\midrule\n"
        + "\n".join(pt_rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}%\n"
        "}\n"
        "\\end{table}\n"
    )
    (gen_dir / "tab_pertask_inference.tex").write_text(tab_pt, encoding="utf-8")

    # --- Table D: Exploratory Per-Cell Breakdown across all 4 tasks ---
    cell_sections: list[str] = []
    for t in TASK_ORDER:
        meta = TASK_META[t]
        if t not in task_analyses:
            cell_sections.append(
                f"\\multicolumn{{9}}{{l}}{{\\textbf{{{meta['label']}}} — {PENDING_TEX}}} \\\\"
            )
            continue
        ta = task_analyses[t]
        cell_sections.append(
            f"\\multicolumn{{9}}{{l}}{{\\textbf{{{meta['label']}}} ($S{{=}}{ta['n_seeds']}$ seeds; per-cell exact $2^{{{ta['n_seeds']}}}$ sign-flip tests)}} \\\\"
        )
        perts_ordered = ["nominal"] + ta["persistent_perts"] + ta["sudden_perts"]
        for p in perts_ordered:
            present_vals = [
                ta["per_condition"][p][m]["mean"] for m in CORE_METHOD_ORDER if m in ta["per_condition"][p]
            ]
            best = max(present_vals) if present_vals else float("-inf")
            row_cells: list[str] = []
            for m in CORE_METHOD_ORDER:
                if m not in ta["per_condition"][p]:
                    row_cells.append("---")
                    continue
                v = ta["per_condition"][p][m]["mean"]
                sd = ta["per_condition"][p][m]["sd"]
                s = f"{_fmt(v, 0)}$\\pm${sd:.0f}"
                row_cells.append(f"\\textbf{{{s}}}" if abs(v - best) <= 0.5 else s)
            cell_sections.append(f"\\quad {_pert_label(p)} & " + " & ".join(row_cells) + " \\\\")
        if t != TASK_ORDER[-1]:
            cell_sections.append(r"\midrule")

    tab_cells = (
        "\\begin{table}[!htbp]\n"
        "\\centering\n"
        f"\\caption{{Per-condition multi-seed mean $\\pm$ between-seed SD episode returns across all four benchmarks ({ep_str} episodes per seed). Bold marks the highest mean per row. At $S{{=}}6$, Holm--Bonferroni cannot reach $<0.05$ on individual cells because the exact sign-flip floor is $p_{{\\min}}{{=}}0.03125$.}}\n"
        "\\label{tab:multiseed-cells}\n"
        "\\scriptsize\n"
        "\\renewcommand{\\arraystretch}{0.95}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\setlength{\\tabcolsep}{2.6pt}\n"
        "\\begin{tabular}{@{}lrrrrrrrr@{}}\n"
        "\\toprule\n"
        "Condition & BC & CalibQD & DT & U-MPPI & MPR & AO-MPC & SP-MPPI & AO-RA \\\\\n"
        "\\midrule\n"
        + "\n".join(cell_sections)
        + "\n\\bottomrule\n"
        "\\end{tabular}%\n"
        "}\n"
        "\\end{table}\n"
    )
    (gen_dir / "tab_multiseed_per_task_cells.tex").write_text(tab_cells, encoding="utf-8")

    # --- pgfplots .dat files for multi-seed cross-task figures ---
    avail_tasks = [t for t in TASK_ORDER if t in task_analyses]
    if avail_tasks:
        # 1. Cross-task BC-normalized Pareto scatter (averaged across available tasks).
        pareto_ms = ["method short_label shift_ms nom_norm shift_norm shift_norm_lo shift_norm_hi s2_pct grp"]
        for m in METHOD_ORDER:
            if not all(m in task_analyses[t]["_seed_series"] for t in avail_tasks):
                continue
            lat_all = np.concatenate([task_analyses[t]["_seed_series"][m]["shift_latency_ms"] for t in avail_tasks])
            nom_all = np.concatenate([task_analyses[t]["_seed_series"][m]["nominal_norm"] for t in avail_tasks])
            sh_all = np.concatenate([task_analyses[t]["_seed_series"][m]["all_shift_mean_norm"] for t in avail_tasks])
            s2_mean = _mean([task_analyses[t]["methods"][m]["shift_s2_pct"] for t in avail_tasks])
            sh_m, sh_lo, sh_hi = percentile_bootstrap_ci(sh_all)
            grp = 1 if m == "calibqd" else (2 if m in ("always_on_mpc", "soda_mpc_style", "always_on_ra_mppi") else 0)
            pareto_ms.append(
                f"{m} {METHOD_SHORT[m]} {float(np.mean(lat_all)):.2f} {float(np.mean(nom_all)):.4f} "
                f"{sh_m:.4f} {sh_m - sh_lo:.4f} {sh_hi - sh_m:.4f} {s2_mean:.1f} {grp}"
            )
        (fig_dir / "plot_multiseed_pareto.dat").write_text("\n".join(pareto_ms) + "\n", encoding="utf-8")

        # 2. Per-task BC-normalized shifted return bars with 95% bootstrap CIs.
        task_bars = [
            "idx task bc bc_lo bc_hi cqd cqd_lo cqd_hi dt dt_lo dt_hi soda soda_lo soda_hi"
        ]
        for idx, t in enumerate(avail_tasks, start=1):
            parts = [str(idx), TASK_META[t]["short"]]
            for m in ("bc_base", "calibqd", "direct_takeover", "soda_mpc_style"):
                s = task_analyses[t]["methods"][m]["all_shift_mean_norm"]
                m_val = s["mean"]
                lo, hi = s["boot_ci95"]
                parts.extend([f"{m_val:.4f}", f"{max(0.0, m_val - lo):.4f}", f"{max(0.0, hi - m_val):.4f}"])
            task_bars.append(" ".join(parts))
        (fig_dir / "plot_multiseed_tasks.dat").write_text("\n".join(task_bars) + "\n", encoding="utf-8")

    return pending_tasks


# ---------------------------------------------------------------------------
# Section 3: Priority 1 Ablations sync (1.1 - 1.4)
# ---------------------------------------------------------------------------


def _metric_val(d: Mapping[str, Any], *keys: str) -> float | None:
    """Return first present scalar or dict['mean'/'rate'/'fraction'] matching candidate keys."""
    for k in keys:
        if k in d and d[k] is not None:
            v = d[k]
            if isinstance(v, Mapping):
                for sub in ("mean", "rate", "fraction", "value"):
                    if sub in v and v[sub] is not None:
                        return float(v[sub])
                if "count" in v and "total" in v and v["total"]:
                    return float(v["count"]) / float(v["total"])
            elif isinstance(v, (int, float, np.number)):
                return float(v)
    return None


def _extract_series(variant_obj: Mapping[str, Any], *metric_keys: str) -> list[float]:
    """Extract per-seed float series, preferring full top-level per_seed over truncated aggregated."""
    per_seed_vals: list[float] = []
    per_seed = variant_obj.get("per_seed")
    entries: list[Mapping[str, Any]] = []
    if isinstance(per_seed, list):
        entries = [e for e in per_seed if isinstance(e, Mapping)]
    elif isinstance(per_seed, Mapping):
        entries = [
            per_seed[sk]
            for sk in sorted(per_seed, key=lambda s: int(s) if str(s).isdigit() else str(s))
            if isinstance(per_seed[sk], Mapping)
        ]
    for mk in metric_keys:
        vals = [float(e[mk]) for e in entries if mk in e and e[mk] is not None]
        if vals:
            per_seed_vals = vals
            break

    agg_vals: list[float] = []
    agg = variant_obj.get("aggregated", variant_obj)
    if isinstance(agg, Mapping):
        for mk in metric_keys:
            if mk not in agg or agg[mk] is None:
                continue
            item = agg[mk]
            if isinstance(item, Mapping):
                for arr_k in ("per_seed", "values"):
                    raw_arr = item.get(arr_k)
                    if isinstance(raw_arr, list) and raw_arr:
                        agg_vals = [float(x) for x in raw_arr if x is not None]
                        break
                    if isinstance(raw_arr, Mapping) and raw_arr:
                        agg_vals = [
                            float(raw_arr[sk])
                            for sk in sorted(raw_arr, key=lambda s: int(s) if str(s).isdigit() else str(s))
                            if raw_arr[sk] is not None
                        ]
                        break
                if not agg_vals and "mean" in item and item["mean"] is not None:
                    agg_vals = [float(item["mean"])]
            elif isinstance(item, list) and item:
                agg_vals = [float(x) for x in item if x is not None]
            elif isinstance(item, (int, float, np.number)):
                agg_vals = [float(item)]
            if agg_vals:
                break

    return per_seed_vals if len(per_seed_vals) >= len(agg_vals) and per_seed_vals else agg_vals


def _fmt_small_sample(vals: Sequence[float], decimals: int = 1, pct: bool = False) -> str:
    """Format S=3 ablation summary as mean +/- SD [min, max] without inferential p-values."""
    if not vals:
        return PENDING_TEX
    arr = np.asarray(vals, dtype=np.float64) * (100.0 if pct else 1.0)
    suf = r"\%" if pct else ""
    if arr.size == 1:
        return f"{_fmt(float(arr[0]), decimals, comma=False)}{suf}"
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    lo = _fmt(float(np.min(arr)), decimals, comma=False)
    hi = _fmt(float(np.max(arr)), decimals, comma=False)
    return f"{_fmt(mean, decimals, comma=False)}$\\pm${sd:.{decimals}f}{suf} [{lo}, {hi}]"


def _sync_ablation_calibration(abl_dir: Path, gen_dir: Path) -> dict[str, Any]:
    """Sync Ablation 1.1: Cross-task offline PAC calibration (Proposition 1)."""
    path = abl_dir / "calibration_4tasks.json"
    if not path.is_file():
        tab = (
            "\\begin{table}[t]\n\\centering\n"
            "\\caption{Cross-task offline calibration at $w{=}5$ across four environments ($S{=}5$ seeds; Proposition~1 verification; auto-populated from \\texttt{outputs/ablations/calibration\\_4tasks.json}).}\n"
            "\\label{tab:abl-calibration-4tasks}\n\\footnotesize\n"
            "\\begin{tabular}{@{}llcccccccc@{}}\n\\toprule\n"
            "Task & Signal & $G$ & Raw $1\\sigma$ & Raw G90 & Split Min & PAC Ov. & PAC Min & $\\min_g \\ge 0.90$ & Probe $\\rho$ \\\\\n\\midrule\n"
            f"{PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} \\\\\n"
            "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        )
        (gen_dir / "tab_abl_calibration_4tasks.tex").write_text(tab, encoding="utf-8")
        return {"status": "pending", "path": str(path)}

    data = json.loads(path.read_text(encoding="utf-8"))
    tasks_obj = data.get("tasks", data)
    rows: list[str] = []
    present_tasks = [t for t in TASK_ORDER if t in tasks_obj]
    for t_idx, t in enumerate(present_tasks):
        td = tasks_obj[t]
        agg = td.get("aggregated", td)
        per_seed = td.get("per_seed", {})
        best_bound = min(
            (
                b
                for src in ("value", "state_delta", "max", "rms")
                if src in agg and (b := _metric_val(agg[src], "pac_mean_bound")) is not None
            ),
            default=None,
        )
        for src in ("value", "state_delta", "max", "rms"):
            if src not in agg:
                continue
            s = agg[src]
            # Infer G and fallback flag from per_seed if present (matches #9 schema).
            g_vals: set[int] = set()
            fallback_any = False
            if isinstance(per_seed, Mapping):
                for se in per_seed.values():
                    src_se = se.get("sources", {}).get(src, {}) if isinstance(se, Mapping) else {}
                    if "num_strata" in src_se:
                        g_vals.add(int(src_se["num_strata"]))
                    if src_se.get("stratum_fallback_triggered"):
                        fallback_any = True
            if g_vals:
                g_str = "/".join(str(g) for g in sorted(g_vals)) + ("$^*$" if fallback_any else "")
            else:
                g_str = str(s.get("G", s.get("num_strata", td.get("G", 4))))

            r1 = _metric_val(s, "raw_1sigma_cov", "raw_1sigma_coverage")
            r90 = _metric_val(s, "raw_gaussian_90_cov", "raw_gaussian_90_coverage")
            sp_min = _metric_val(s, "split_min_stratum_cov", "split_min_stratum_coverage")
            pac_ov = _metric_val(s, "pac_overall_cov", "pac_overall_coverage")
            pac_min = _metric_val(s, "pac_min_stratum_cov", "pac_min_stratum_coverage")
            sp_comp = _metric_val(s, "split_simultaneous_ge_90")
            pac_comp = _metric_val(s, "pac_simultaneous_ge_90", "simultaneous_90_compliance_rate", "pac_compliance_rate")
            bnd = _metric_val(s, "pac_mean_bound")
            rho = _metric_val(s, "probe_rho", "combined_probe_spearman_rho", "test_rho")
            sig_display = {
                "value": "Value",
                "state_delta": "State-delta",
                "max": "Max",
                "rms": r"\textbf{$L_2$ quad.}",
            }
            lbl = sig_display.get(src, src.replace("_", r"\_"))
            comp_str = (
                f"{sp_comp * 100.0:.0f}\\% / {pac_comp * 100.0:.0f}\\%"
                if sp_comp is not None and pac_comp is not None
                else (f"{pac_comp * 100.0:.0f}\\%" if pac_comp is not None else "---")
            )
            if bnd is None:
                bnd_str = "---"
            else:
                raw_b = f"{bnd:.1f}" if bnd >= 100.0 else f"{bnd:.2f}"
                bnd_str = f"\\textbf{{{raw_b}}}" if best_bound is not None and abs(bnd - best_bound) <= 1e-6 else raw_b
            rows.append(
                f"{TASK_META[t]['short']} & {lbl} & {g_str} "
                f"& {f'{r1 * 100.0:.1f}\\%' if r1 is not None else '---'} "
                f"& {f'{r90 * 100.0:.1f}\\%' if r90 is not None else '---'} "
                f"& {f'{sp_min * 100.0:.1f}\\%' if sp_min is not None else '---'} "
                f"& {f'{pac_ov * 100.0:.1f}\\%' if pac_ov is not None else '---'} "
                f"& {f'{pac_min * 100.0:.1f}\\%' if pac_min is not None else '---'} "
                f"& {comp_str} "
                f"& {bnd_str} "
                f"& {f'{rho:.3f}' if rho is not None else '---'} \\\\"
            )
        if t_idx + 1 < len(present_tasks):
            rows.append(r"\midrule")
    tab = (
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Cross-task offline calibration at $w{=}5$ across four environments ($S{=}5$ seeds; Proposition~1 check). Raw $1\\sigma$ targets $68.3\\%$; Raw G90 ($1.645\\sigma$), Split ($\\alpha{=}0.10$), and PAC ($\\alpha{=}0.10, \\delta{=}0.10$) target $90\\%$. Column $\\min_g{\\ge}0.90$ shows the fraction of seeds achieving simultaneous per-stratum coverage (Split / PAC); Bound gives the mean PAC half-width (bold marks tightest per task).}\n"
        "\\label{tab:abl-calibration-4tasks}\n\\footnotesize\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\setlength{\\tabcolsep}{3.0pt}\n"
        "\\begin{tabular}{@{}llccccccccc@{}}\n\\toprule\n"
        "Task & Signal & $G$ & Raw $1\\sigma$ & Raw G90 & Split Min & PAC Ov. & PAC Min & $\\min_g{\\ge}0.90$ (Sp/PAC) & Bound & Probe $\\rho$ \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    (gen_dir / "tab_abl_calibration_4tasks.tex").write_text(tab, encoding="utf-8")
    return {"status": "ok", "path": str(path), "rows": len(rows)}


def _sync_ablation_decoupled_prior(abl_dir: Path, gen_dir: Path) -> dict[str, Any]:
    """Sync Ablation 1.2: Decoupled priors (S=3 descriptive stats, no p-values)."""
    path = abl_dir / "decoupled_prior.json"
    if not path.is_file():
        tab = (
            "\\begin{table}[t]\n\\centering\n"
            "\\caption{Decoupled-prior ablation ($S{=}3$ seeds; mean $\\pm$ SD [min, max]; no inferential $p$-values at $S{=}3$; auto-populated from \\texttt{outputs/ablations/decoupled\\_prior.json}).}\n"
            "\\label{tab:abl-decoupled-prior}\n\\footnotesize\n"
            "\\begin{tabular}{@{}llcccc@{}}\n\\toprule\n"
            "Task & Variant & Archive Fill & Elite Gap Cut & Nominal Return & Shifted Return \\\\\n\\midrule\n"
            f"{PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} \\\\\n"
            "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        )
        (gen_dir / "tab_abl_decoupled_prior.tex").write_text(tab, encoding="utf-8")
        return {"status": "pending", "path": str(path)}

    data = json.loads(path.read_text(encoding="utf-8"))
    tasks_obj = data.get("tasks", data)
    variant_labels = (
        ("coupled_narrow", r"Coupled narrow ($\pi_{\text{nom}}$)"),
        ("coupled_broad", r"Coupled broad ($\pi_{\text{prior}}$)"),
        ("decoupled_calibqd", r"\textbf{Decoupled CalibQD}"),
        ("decoupled", r"\textbf{Decoupled CalibQD}"),
    )
    rows: list[str] = []
    present_tasks = [t for t in TASK_ORDER if t in tasks_obj]
    for t_idx, t in enumerate(present_tasks):
        variants = tasks_obj[t].get("variants", tasks_obj[t])
        seen_decoupled = False
        for vkey, vlbl in variant_labels:
            if vkey not in variants:
                continue
            if vkey in ("decoupled_calibqd", "decoupled"):
                if seen_decoupled:
                    continue
                seen_decoupled = True
            v = variants[vkey]
            rows.append(
                f"{TASK_META[t]['short']} & {vlbl} "
                f"& {_fmt_small_sample(_extract_series(v, 'archive_fill'), 1, pct=True)} "
                f"& {_fmt_small_sample(_extract_series(v, 'elite_gap_reduction'), 1, pct=True)} "
                f"& {_fmt_small_sample(_extract_series(v, 'nominal_return'), 1)} "
                f"& {_fmt_small_sample(_extract_series(v, 'shifted_return'), 1)} \\\\"
            )
        if t_idx + 1 < len(present_tasks):
            rows.append(r"\midrule")
    tab = (
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Decoupled-prior ablation ($S{=}3$ seeds; mean $\\pm$ SD [min, max]; no $p$-values reported at $S{=}3$ because $p_{\\min}{=}0.25$).}\n"
        "\\label{tab:abl-decoupled-prior}\n\\footnotesize\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}llcccc@{}}\n\\toprule\n"
        "Task & Variant & Grid Fill & Elite Gap Cut & Nominal Return & Shifted Return \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    (gen_dir / "tab_abl_decoupled_prior.tex").write_text(tab, encoding="utf-8")
    return {"status": "ok", "path": str(path), "rows": len(rows)}


def _sync_ablation_horizon_beta(abl_dir: Path, gen_dir: Path, fig_dir: Path) -> dict[str, Any]:
    """Sync Ablation 1.3: Horizon-matched spread & beta_val sensitivity (S=3)."""
    path = abl_dir / "horizon_and_beta.json"
    if not path.is_file():
        tab = (
            "\\begin{table}[t]\n\\centering\n"
            "\\caption{Horizon-matched spread and $\\beta_v$ sensitivity ablation on \\texttt{Walker2d-v5} ($S{=}3$ seeds; mean $\\pm$ SD [min, max]; auto-populated from \\texttt{outputs/ablations/horizon\\_and\\_beta.json}).}\n"
            "\\label{tab:abl-horizon-beta}\n\\footnotesize\n"
            "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
            "Configuration & Probe $\\rho$ & Min Stratum Cov. & $H{=}25$ Scale & Archive Fill & Elite Gap Cut \\\\\n\\midrule\n"
            f"{PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} \\\\\n"
            "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        )
        (gen_dir / "tab_abl_horizon_beta.tex").write_text(tab, encoding="utf-8")
        return {"status": "pending", "path": str(path)}

    data = json.loads(path.read_text(encoding="utf-8"))
    modes = data.get("spread_modes", {})
    mode_labels = (
        ("all_latent", "All-latent spread"),
        ("all_state_anchored", "All-state-anchored spread"),
        ("horizon_matched", r"\textbf{Horizon-matched (CalibQD)}"),
    )
    rows: list[str] = []
    for mkey, mlbl in mode_labels:
        if mkey not in modes:
            continue
        m = modes[mkey]
        rows.append(
            f"{mlbl} "
            f"& {_fmt_small_sample(_extract_series(m, 'probe_rho'), 3)} "
            f"& {_fmt_small_sample(_extract_series(m, 'min_stratum_cov'), 1, pct=True)} "
            f"& {_fmt_small_sample(_extract_series(m, 'h25_val_ref'), 2)} "
            f"& {_fmt_small_sample(_extract_series(m, 'archive_fill'), 1, pct=True)} "
            f"& {_fmt_small_sample(_extract_series(m, 'elite_gap_reduction'), 1, pct=True)} "
            f"& {_fmt_small_sample(_extract_series(m, 'shifted_return'), 1)} \\\\"
        )

    beta_sweep = data.get("beta_val_sweep", {})
    if beta_sweep:
        rows.append(r"\midrule")
        dat_lines = ["beta fill_mean fill_sd gap_red_mean gap_red_sd win_niches_mean"]
        for bkey in sorted(beta_sweep, key=lambda x: float(x)):
            b = beta_sweep[bkey]
            fills = _extract_series(b, "archive_fill")
            gaps = _extract_series(b, "elite_gap_reduction")
            wins = _extract_series(b, "shifted_winning_niches")
            sh_rets = _extract_series(b, "shifted_return")
            rows.append(
                f"$\\beta_v = {bkey}$ & --- & --- & --- "
                f"& {_fmt_small_sample(fills, 1, pct=True)} "
                f"& {_fmt_small_sample(gaps, 1, pct=True)} "
                f"& {_fmt_small_sample(sh_rets, 1)} \\\\"
            )
            if fills and gaps:
                dat_lines.append(
                    f"{float(bkey):.1f} {float(np.mean(fills)) * 100.0:.2f} "
                    f"{float(np.std(fills, ddof=1)) * 100.0 if len(fills) >= 2 else 0.0:.2f} "
                    f"{float(np.mean(gaps)) * 100.0:.2f} "
                    f"{float(np.std(gaps, ddof=1)) * 100.0 if len(gaps) >= 2 else 0.0:.2f} "
                    f"{float(np.mean(wins)) if wins else 0.0:.2f}"
                )
        (fig_dir / "plot_abl_beta.dat").write_text("\n".join(dat_lines) + "\n", encoding="utf-8")

    tab = (
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Horizon-matched value spread and $\\beta_v$ sensitivity on \\texttt{Walker2d-v5} ($S{=}3$ seeds; mean $\\pm$ SD [min, max]; no $p$-values reported at $S{=}3$). Shifted Return reports closed-loop mean return across $1.5\\times$ mass/$0.7\\times$ actuator and $2.0\\times$ mass shifts.}\n"
        "\\label{tab:abl-horizon-beta}\n\\footnotesize\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\setlength{\\tabcolsep}{2.8pt}\n"
        "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
        "Configuration & Probe $\\rho$ & Min Stratum Cov. & $H{=}25$ Scale & Grid Fill & Elite Gap Cut & Shifted Return \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    (gen_dir / "tab_abl_horizon_beta.tex").write_text(tab, encoding="utf-8")
    return {"status": "ok", "path": str(path), "rows": len(rows)}


def _pull_overall_or_cond(
    overall: Mapping[str, Any],
    entry: Mapping[str, Any],
    cond_objs: Sequence[Mapping[str, Any]],
    *keys: str,
) -> list[float]:
    """Pull per-seed metric from overall, entry, or mean across per_condition dicts."""
    vals = _extract_series(overall, *keys) if overall else []
    if vals:
        return vals
    vals = _extract_series(entry, *keys)
    if vals:
        return vals
    if cond_objs:
        per_cond_series = [_extract_series(c, *keys) for c in cond_objs]
        per_cond_series = [s for s in per_cond_series if s]
        if per_cond_series:
            n_s = min(len(s) for s in per_cond_series)
            return [_mean([s[i] for s in per_cond_series]) for i in range(n_s)]
    return []


def _sync_ablation_niche_scoring(abl_dir: Path, gen_dir: Path, fig_dir: Path) -> dict[str, Any]:
    """Sync Ablation 1.4: Adapted niche scoring eta sweep (Proposition 2, S=3)."""
    path = abl_dir / "adapted_niche_scoring.json"
    if not path.is_file():
        tab = (
            "\\begin{table}[t]\n\\centering\n"
            "\\caption{Adapted niche scoring terminal-value weight $\\eta$ sweep (Proposition~2 verification; $S{=}3$ seeds; auto-populated from \\texttt{outputs/ablations/adapted\\_niche\\_scoring.json}).}\n"
            "\\label{tab:abl-niche-scoring}\n\\footnotesize\n"
            "\\begin{tabular}{@{}llcccc@{}}\n\\toprule\n"
            "Task & $\\eta$ & Mean Shifted Return & Crash Rate & Mean Ep.\\ Len. & Shift T3 \\\\\n\\midrule\n"
            f"{PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} \\\\\n"
            "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        )
        (gen_dir / "tab_abl_niche_scoring.tex").write_text(tab, encoding="utf-8")
        return {"status": "pending", "path": str(path)}

    data = json.loads(path.read_text(encoding="utf-8"))
    tasks_obj = data.get("tasks", data)
    rows: list[str] = []
    dat_lines = ["task_id task eta mean_return sd_return crash_rate ep_len"]
    present_tasks = [t for t in TASK_ORDER if t in tasks_obj]
    for t_idx, t in enumerate(present_tasks):
        td = tasks_obj[t]
        eta_sweep = td.get("eta_sweep", {})
        for ekey in sorted(eta_sweep, key=lambda x: float(x)):
            e = eta_sweep[ekey]
            overall = e.get("overall", {}) if isinstance(e.get("overall"), Mapping) else {}
            cond_objs = list(e.get("per_condition", {}).values()) if isinstance(e.get("per_condition"), Mapping) else []

            rets = _pull_overall_or_cond(overall, e, cond_objs, "mean_return", "return")
            if not rets and cond_objs:
                c_series = [c["per_seed"] for c in cond_objs if isinstance(c.get("per_seed"), list) and c["per_seed"]]
                if c_series:
                    n_s = min(len(s) for s in c_series)
                    rets = [_mean([float(s[i]) for s in c_series]) for i in range(n_s)]
            deltas = _pull_overall_or_cond(overall, e, cond_objs, "delta_vs_eta0")
            crashes = _pull_overall_or_cond(
                overall, e, cond_objs, "switched_crash_rate", "crash_rate", "switched_crash_episode_frac"
            )
            ep_lens = _pull_overall_or_cond(overall, e, cond_objs, "mean_episode_length", "episode_length")
            s2s = _pull_overall_or_cond(overall, e, cond_objs, "s2_rate")

            is_zero = abs(float(ekey)) <= 1e-9
            eta_lbl = r"\textbf{0.0 (Eq.~\ref{eq:horizon-norm})}" if is_zero else f"{float(ekey):.2f}"
            delta_str = "---" if is_zero else (_fmt_small_sample(deltas, 1) if deltas else "---")
            rows.append(
                f"{TASK_META[t]['short']} & {eta_lbl} "
                f"& {_fmt_small_sample(rets, 1)} "
                f"& {delta_str} "
                f"& {_fmt_small_sample(ep_lens, 1) if ep_lens else '---'} "
                f"& {_fmt_small_sample(s2s, 1, pct=True) if s2s else '---'} \\\\"
            )
            if rets:
                dat_lines.append(
                    f"{t_idx} {t} {float(ekey):.2f} {float(np.mean(rets)):.2f} "
                    f"{float(np.std(rets, ddof=1)) if len(rets) >= 2 else 0.0:.2f} "
                    f"{float(np.mean(crashes)) * 100.0 if crashes else 0.0:.2f} "
                    f"{float(np.mean(ep_lens)) if ep_lens else 0.0:.1f}"
                )
        if t_idx + 1 < len(present_tasks):
            rows.append(r"\midrule")
    if len(dat_lines) > 1:
        (fig_dir / "plot_abl_eta.dat").write_text("\n".join(dat_lines) + "\n", encoding="utf-8")

    tab = (
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Backup-skill scoring sensitivity to stale nominal terminal weight $\\eta$ across three severe faults per task (\\texttt{Walker2d-v5}: $1.5\\times$ mass/$0.7\\times$ act., $2.0\\times$ mass, zero-torque knee $0.0\\times$; \\texttt{Hopper-v5}: $1.5\\times$ mass/$0.7\\times$ act., $2.0\\times$ mass, zero-torque leg $0.0\\times$; Lemma~1 check; $S{=}3$ seeds; mean $\\pm$ SD [min, max]; no $p$-values reported at $S{=}3$). All severe-fault episodes fall below $50\\%$ of nominal BC return ($100\\%$ nominal-relative crash rate), so mean episode length tracks survival.}\n"
        "\\label{tab:abl-niche-scoring}\n\\footnotesize\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{@{}llcccc@{}}\n\\toprule\n"
        "Task & $\\eta$ & Mean Shifted Return & $\\Delta$ vs.\\ $\\eta{=}0$ & Mean Ep.\\ Len. & Shift T3 \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    (gen_dir / "tab_abl_niche_scoring.tex").write_text(tab, encoding="utf-8")
    return {"status": "ok", "path": str(path), "rows": len(rows)}


def _sync_ablation_posthoc_switch(abl_dir: Path, gen_dir: Path) -> dict[str, Any]:
    """Sync optional Post-Hoc Diagnostic (Option 1: switch_margin=1e-6 vs locked 0.0)."""
    path = abl_dir / "posthoc_switch_gate.json"
    if not path.is_file():
        tab = (
            "\\begin{table}[t]\n\\centering\n"
            "\\caption{\\textbf{Post-hoc diagnostic} (Option~1, non-confirmatory): activating the existing dominance check (\\texttt{switch\\_margin}${=}10^{-6}$ vs.\\ locked $0.0$) on cached 6-seed checkpoints (auto-populated from \\texttt{outputs/ablations/posthoc\\_switch\\_gate.json}).}\n"
            "\\label{tab:abl-posthoc-switch}\n\\footnotesize\n"
            "\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n"
            "Task & Nom.\\ (\\%BC) & $\\Delta$ Nom.\\ vs.\\ Lock & Shift Mean & $\\Delta$ Shift ($p$) vs.\\ Lock & Shift vs.\\ DT & Lat.\\ (ms) & Shift T3 (Sw.) \\\\\n\\midrule\n"
            f"{PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} & {PENDING_TEX} \\\\\n"
            "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        )
        (gen_dir / "tab_abl_posthoc_switch.tex").write_text(tab, encoding="utf-8")
        return {"status": "pending", "path": str(path)}

    data = json.loads(path.read_text(encoding="utf-8"))
    tasks_obj = data.get("tasks", {})
    rows: list[str] = []
    for t in TASK_ORDER:
        if t not in tasks_obj:
            continue
        agg = tasks_obj[t].get("aggregated", {})
        nom_m = _metric_val(agg, "nominal_return")
        nom_par = _metric_val(agg, "nominal_parity_vs_bc_pct")
        sh_m = _metric_val(agg, "all_shift_mean")
        lat_m = _metric_val(agg, "shift_step_ms")
        s2_m = _metric_val(agg, "shift_s2_rate")
        vs_lock = agg.get("paired_vs_locked_calibqd", {})
        vs_dt = agg.get("paired_vs_direct_takeover", {})
        d_nom = _metric_val(vs_lock.get("nominal_return", {}), "delta_mean")
        d_sh = _metric_val(vs_lock.get("all_shift_mean", {}), "delta_mean")
        p_sh = _metric_val(vs_lock.get("all_shift_mean", {}), "exact_p")
        d_dt = _metric_val(vs_dt.get("all_shift_mean", {}), "delta_mean")
        sw_m = _metric_val(agg, "shift_switch_rate")
        d_sh_str = (
            f"{_fmt_signed(d_sh, 1)} ({_fmt_p(p_sh)})"
            if d_sh is not None and p_sh is not None
            else (_fmt_signed(d_sh, 1) if d_sh is not None else "---")
        )
        rows.append(
            f"{TASK_META[t]['short']} "
            f"& {f'{_fmt(nom_m, 1)} ({nom_par:.1f}\\%)' if nom_m is not None and nom_par is not None else '---'} "
            f"& {_fmt_signed(d_nom, 1) if d_nom is not None else '---'} "
            f"& {_fmt(sh_m, 1) if sh_m is not None else '---'} "
            f"& {d_sh_str} "
            f"& {_fmt_signed(d_dt, 1) if d_dt is not None else '---'} "
            f"& {f'{lat_m:.2f}' if lat_m is not None else '---'} "
            f"& {f'{s2_m * 100.0:.1f}\\% ({sw_m * 100.0:.2f}\\%)' if s2_m is not None and sw_m is not None else (f'{s2_m * 100.0:.1f}\\%' if s2_m is not None else '---')} \\\\"
        )

    pooled = data.get("pooled_cross_task", {})
    pooled_note = ""
    if pooled:
        p_nom_l = pooled.get("nominal_norm", {}).get("vs_calibqd", {})
        p_sh_l = pooled.get("all_shift_mean_norm", {}).get("vs_calibqd", {})
        p_sh_dt = pooled.get("all_shift_mean_norm", {}).get("vs_direct_takeover", {})
        p_sh_bc = pooled.get("all_shift_mean_norm", {}).get("vs_bc_base", {})
        parts = []
        if "delta_mean" in p_nom_l:
            parts.append(
                f"pooled BC-norm.\\ nominal $\\Delta={_fmt_signed_math(float(p_nom_l['delta_mean']), 3, False)}$ vs.\\ default"
            )
        if "delta_mean" in p_sh_l:
            parts.append(
                f"pooled BC-norm.\\ shift $\\Delta={_fmt_signed_math(float(p_sh_l['delta_mean']), 3, False)}$ vs.\\ default"
            )
        if "delta_mean" in p_sh_bc:
            parts.append(f"${_fmt_signed_math(float(p_sh_bc['delta_mean']), 3, False)}$ vs.\\ BC")
        if "delta_mean" in p_sh_dt:
            parts.append(f"${_fmt_signed_math(float(p_sh_dt['delta_mean']), 3, False)}$ vs.\\ DT")
        if parts:
            pooled_note = " Pooled $N{=}24$ deltas: " + ", ".join(parts) + "."

    tab = (
        "\\begin{table}[!htbp]\n\\centering\n"
        f"\\caption{{Dominance-margin sensitivity check on seeds $0$--$5$: setting the Tier~2 switch margin to $\\delta_{{\\text{{sw}}}}{{=}}10^{{-6}}$ versus $\\delta_{{\\text{{sw}}}}{{=}}0.0$ without uncertainty scaling.{pooled_note}}}\n"
        "\\label{tab:abl-posthoc-switch}\n\\footnotesize\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\setlength{\\tabcolsep}{3.2pt}\n"
        "\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n"
        "Task & Nom.\\ (\\%BC) & $\\Delta$ Nom.\\ vs.\\ Def. & Shift Mean & $\\Delta$ Shift ($p$) vs.\\ Def. & Shift vs.\\ DT & Lat.\\ (ms) & Shift T3 (Sw.) \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    (gen_dir / "tab_abl_posthoc_switch.tex").write_text(tab, encoding="utf-8")
    return {"status": "ok", "path": str(path), "rows": len(rows)}


# ---------------------------------------------------------------------------
# Section 4: Config parity & TeX integrity verification
# ---------------------------------------------------------------------------


def check_config_parity() -> dict[str, Any]:
    """Record exact differences between single-init validation and locked multi-seed configs."""
    val_cfg_path = ROOT / "configs" / "walker2d_validation.json"
    ms_cfg_path = ROOT / "configs" / "positive_eval_locked.json"
    if not (val_cfg_path.is_file() and ms_cfg_path.is_file()):
        return {"status": "missing_configs"}
    val_cfg = json.loads(val_cfg_path.read_text(encoding="utf-8"))
    ms_cfg = json.loads(ms_cfg_path.read_text(encoding="utf-8"))
    diffs: dict[str, dict[str, Any]] = {}
    for sec in ("world_model", "conformal", "qd", "agent", "train"):
        a = val_cfg.get(sec, {})
        b = ms_cfg.get(sec, {})
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                diffs[f"{sec}.{k}"] = {"walker2d_validation": a.get(k), "positive_eval_locked": b.get(k)}
    return {"status": "verified", "differences": diffs}


def verify_tex_document(tex_path: Path, bib_path: Path) -> dict[str, Any]:
    """Verify citations, labels, cross-references, and zero pending markers in a TeX document."""
    tex = tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")

    # Expand \input{...} relative to tex_path.parent for complete label/pending inspection.
    expanded = [tex]
    for inc in re.findall(r"\\input\{([^}]+)\}", tex):
        inc_p = tex_path.parent / (inc if inc.endswith(".tex") else f"{inc}.tex")
        if inc_p.is_file():
            expanded.append(inc_p.read_text(encoding="utf-8"))
    full_tex = "\n".join(expanded)

    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited_keys: set[str] = set()
    for group in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", full_tex):
        for k in group.split(","):
            cited_keys.add(k.strip())

    labels = set(re.findall(r"\\label\{([^}]+)\}", full_tex))
    refs: set[str] = set()
    for group in re.findall(r"\\[cC]?ref\{([^}]+)\}", full_tex):
        for r in group.split(","):
            refs.add(r.strip())

    pending_hits = len(re.findall(r"\[PENDING\]|\\pending\{", full_tex))
    return {
        "bib_keys": len(bib_keys),
        "cited_keys": len(cited_keys),
        "uncited_bib_keys": sorted(bib_keys - cited_keys),
        "missing_bib_keys": sorted(cited_keys - bib_keys),
        "undefined_refs": sorted(refs - labels),
        "pending_markers": pending_hits,
    }


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def _sync_causal_ablations(causal_dir: Path, gen_dir: Path) -> dict[str, Any]:
    """Generate LaTeX tables for leak-free calibration, GPU/CPU latency, and causal ablations."""
    status: dict[str, Any] = {}

    # 1. Leak-free multi-task calibration table.
    cal_path = causal_dir / "calibration_4tasks_leakfree.json"
    if cal_path.is_file():
        cal_raw = json.loads(cal_path.read_text(encoding="utf-8"))
        seeds_used = cal_raw.get("seeds", [])
        n_seeds = len(seeds_used) if seeds_used else 6
        seed_span = f"{min(seeds_used)}$--${max(seeds_used)}" if seeds_used else "6$--$11"
        rows: list[str] = []
        for t in TASK_ORDER:
            td = cal_raw.get("tasks", {}).get(t)
            if not td:
                continue
            w5_ov = td["w5_overall"]
            w5_min = td["w5_worst_stratum"]
            w5_rho = td["w5_rho"]
            h25_ov = td["h25_overall"]
            h25_min = td["h25_worst_stratum"]
            ps = td.get("per_seed", {})
            raw1_vals = [ps[k]["w5"]["raw_1sigma_coverage"] for k in sorted(ps, key=int)]
            raw1_mean = float(np.mean(raw1_vals)) if raw1_vals else 0.0
            rows.append(
                f"{TASK_META[t]['label']} & {raw1_mean:.3f} & {w5_ov['mean']:.3f}$\\pm${w5_ov['sd']:.3f} "
                f"& {w5_min['mean']:.3f}$\\pm${w5_min['sd']:.3f} & {td['w5_pass_count']}/{w5_ov['n']} "
                f"& {w5_rho['mean']:.3f}$\\pm${w5_rho['sd']:.3f} "
                f"& {h25_ov['mean']:.3f}$\\pm${h25_ov['sd']:.3f} & {h25_min['mean']:.3f}$\\pm${h25_min['sd']:.3f} \\\\"
            )
        tab = (
            "\\begin{table}[!htbp]\n\\centering\n"
            f"\\caption{{Leak-free conformal calibration across evaluated environments ($S{{=}}{n_seeds}$, seeds ${seed_span}$). Preprocessing, spread floors, Mondrian stratum bin edges, and signal selection fit strictly on $\\mathcal{{D}}_{{\\text{{val}}}}^{{\\text{{wm}}}}$; $w{{=}}5$ uses PAC rank selection ($\\alpha{{=}}0.10, \\delta_{{\\text{{PAC}}}}{{=}}0.10$) and $H{{=}}25$ uses Monte Carlo return targets with split-conformal calibration (target $0.90$).}}\n"
            "\\label{tab:cal-leakfree}\n\\footnotesize\n\\renewcommand{\\arraystretch}{0.98}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\setlength{\\tabcolsep}{3.0pt}\n"
            "\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n"
            "Environment & Raw $1\\sigma$ & $w{=}5$ Overall & $w{=}5$ Worst & Pass $\\ge 0.90$ & $w{=}5$ Test $\\rho$ & $H{=}25$ MC Overall & $H{=}25$ MC Worst \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
        )
        (gen_dir / "tab_calibration_leakfree.tex").write_text(tab, encoding="utf-8")
        status["calibration_leakfree"] = {"status": "ok", "source": str(cal_path)}

    # 2. GPU CUDA Graphs + CPU 1t / 4t warmed end-to-end latency table.
    lat_path = causal_dir / "latency_profile.json"
    if lat_path.is_file():
        lat_raw = json.loads(lat_path.read_text(encoding="utf-8"))
        backend_labels = [
            ("gpu_cuda_graphs", "GPU (CUDA Graphs)"),
            ("cpu_1t", "CPU (1 thread)"),
            ("cpu_4t", "CPU (4 threads)"),
        ]
        ctrl_labels = [
            ("nominal_bc_nominal", "Nominal BC (nom.)"),
            ("calibqd_nominal", "CalibQD (nom.)"),
            ("calibqd_shifted", "CalibQD (shifted)"),
            ("mpr_matched_shifted", "Explicit-Elite Bank (shifted)"),
            ("direct_takeover_shifted", "Direct Takeover (shifted)"),
            ("sp_mppi_s2_shifted", "SP-MPPI stride 2 (shifted)"),
            ("calibqd_coupled_ridge_shifted", "CalibQD-CoupledRidge (shifted)"),
            ("calibqd_online_sgd_shifted", "CalibQD-OnlineSGD (shifted)"),
        ]
        rows = []
        for b_idx, (b_key, b_lbl) in enumerate(backend_labels):
            b_data = lat_raw.get("backends", {}).get(b_key)
            if not b_data:
                continue
            if b_idx > 0:
                rows.append(r"\midrule")
            for c_key, c_lbl in ctrl_labels:
                st = b_data["controllers"].get(c_key)
                if not st:
                    continue
                rows.append(
                    f"{b_lbl} & {c_lbl} & {st['mean_step_ms']:.2f} ({st['mean_act_ms']:.2f}+{st['mean_observe_ms']:.2f}) "
                    f"& {st['p50_step_ms']:.2f} & {st['p95_step_ms']:.2f} & {st['p99_step_ms']:.2f} "
                    f"& {st['max_hz_p95']:.1f} & {st['s2_rate'] * 100.0:.1f}\\% \\\\"
                )
        tab = (
            "\\begin{table}[!htbp]\n\\centering\n"
            "\\caption{Warmed end-to-end controller latency (action selection plus online transition update, ms/step) measured from saved stage checkpoints across GPU CUDA Graphs and single- and quad-core CPU budgets.}\n"
            "\\label{tab:latency-profile}\n\\footnotesize\n\\renewcommand{\\arraystretch}{0.96}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\setlength{\\tabcolsep}{3.0pt}\n"
            "\\begin{tabular}{@{}llcccccc@{}}\n\\toprule\n"
            "Hardware & Controller & Mean (act+obs) & $p_{50}$ & $p_{95}$ & $p_{99}$ & $p_{95}$ Hz & Tier~3 \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
        )
        (gen_dir / "tab_latency_profile.tex").write_text(tab, encoding="utf-8")
        status["latency_profile"] = {"status": "ok"}

    # 3. Single-factor causal ablations (detector, explicit-elite bank vs distilled, adapter, TD3+BC).
    det_p = causal_dir / "detector_3way.json"
    mpr_p = causal_dir / "mpr_distillation.json"
    adp_p = causal_dir / "online_adapter_cmp.json"
    td3_p = causal_dir / "td3bc_plugin.json"
    if det_p.is_file() and mpr_p.is_file() and adp_p.is_file() and td3_p.is_file():
        det_d = json.loads(det_p.read_text(encoding="utf-8"))["tasks"]
        mpr_d = json.loads(mpr_p.read_text(encoding="utf-8"))["tasks"]
        adp_d = json.loads(adp_p.read_text(encoding="utf-8"))["tasks"]
        td3_d = json.loads(td3_p.read_text(encoding="utf-8"))["tasks"]
        present_tasks = [t for t in TASK_ORDER if t in det_d and t in mpr_d and t in adp_d and t in td3_d]

        def _row(block: str, label: str, src_map: dict[str, Any], key: str) -> str | None:
            if not all(key in src_map[t]["summary"] for t in present_tasks):
                return None
            cells: list[str] = []
            for t in present_tasks:
                st = src_map[t]["summary"][key]
                cells.append(
                    f"{_fmt(st['persistent_return']['mean'], 1)} ({st['shifted_step_ms']['mean']:.2f}\\,ms)"
                )
            al_mean = float(np.mean([src_map[t]["summary"][key]["nominal_alarm_rate"]["mean"] * 100.0 for t in present_tasks]))
            return f"{block} & {label} & " + " & ".join(cells) + f" & {al_mean:.1f}\\% \\\\"

        dist_key = "calibqd_distilled" if all("calibqd_distilled" in mpr_d[t]["summary"] for t in present_tasks) else "calibqd_combined"
        diag_key = "calibqd_diagonal" if all("calibqd_diagonal" in adp_d[t]["summary"] for t in present_tasks) else "calibqd_combined"
        candidates = [
            ("Detector", "Conformal dynamics CUSUM", det_d, "calibqd_conformal_dyn"),
            ("Detector", "Combined (TD + dynamics)", det_d, "calibqd_combined"),
            ("Detector", "Dynamics RMSE only", det_d, "calibqd_rmse_only"),
            ("Detector", "Conformal TD/CUSUM only", det_d, "calibqd_conformal_only"),
            None,
            ("Representation", "Explicit elite bank (matched)", mpr_d, "mpr_matched"),
            ("Representation", "Distilled LatentActor", mpr_d, dist_key),
            None,
            ("Adapter", "Coupled random-feature ridge", adp_d, "calibqd_coupled_ridge"),
            ("Adapter", "Diagonal-affine ridge", adp_d, diag_key),
            ("Adapter", "Online residual-MLP SGD", adp_d, "calibqd_online_sgd"),
            None,
            ("System 1 RL", "TD3+BC (System 1 only)", td3_d, "td3bc"),
            ("System 1 RL", "CalibQD + TD3+BC", td3_d, "calibqd_td3bc"),
            ("System 1 RL", "Direct Takeover + TD3+BC", td3_d, "dt_td3bc"),
        ]
        rows = []
        for item in candidates:
            if item is None:
                rows.append(r"\midrule")
                continue
            r_str = _row(*item)
            if r_str is not None:
                rows.append(r_str)
        hdr_tasks = " & ".join(TASK_META[t]["short"] for t in present_tasks)
        col_spec = "@{}ll" + ("c" * len(present_tasks)) + "c@{}"
        tab = (
            "\\begin{table}[!htbp]\n\\centering\n"
            "\\caption{Single-factor causal ablations across evaluated environments. Each cell reports mean persistent-shift return and warmed end-to-end shifted latency (ms/step); Nom.\\ Alarm reports mean nominal alarm rate across tasks.}\n"
            "\\label{tab:causal-ablations}\n\\footnotesize\n\\renewcommand{\\arraystretch}{0.96}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\setlength{\\tabcolsep}{2.8pt}\n"
            f"\\begin{{tabular}}{{{col_spec}}}\n\\toprule\n"
            f"Factor & Variant & {hdr_tasks} & Nom.\\ Alarm \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
        )
        (gen_dir / "tab_causal_ablations.tex").write_text(tab, encoding="utf-8")
        status["causal_suite"] = {"status": "ok"}

    # 4. Horizon-matched vs all-latent + terminal-value weight eta sweep.
    hor_p = causal_dir / "horizon_6seed.json"
    eta_p = causal_dir / "eta_with_refs.json"
    if hor_p.is_file() and eta_p.is_file():
        hor_d = json.loads(hor_p.read_text(encoding="utf-8"))["tasks"]
        eta_d = json.loads(eta_p.read_text(encoding="utf-8"))["tasks"]
        eta_tasks = [t for t in TASK_ORDER if t in eta_d]
        rows = [
            r"\multicolumn{6}{l}{\textbf{Panel A: Horizon-matched vs.\ all-latent spread ablation}} \\",
            r"Environment & Variant & $w{=}5$ Test $\rho$ & Shifted Return & Elites & Exact $2^{S}$ $p$ \\",
            r"\midrule",
        ]
        for t in ("walker2d", "hopper"):
            if t not in hor_d:
                continue
            td = hor_d[t]
            hm = td["horizon_matched"]
            lat = td["all_latent"]
            ps = td["per_seed"]
            keys = sorted(ps, key=int)
            p_exact, _ = paired_sign_flip_pvalue(
                [ps[k]["horizon_matched"]["shifted_mean"] for k in keys],
                [ps[k]["all_latent"]["shifted_mean"] for k in keys],
            )
            rows.append(
                f"{TASK_META[t]['label']} & Horizon-matched ($w{{=}}5$ state, $H{{=}}25$ lat.) "
                f"& {hm['w5_rho_mean']:.3f}$\\pm${hm['w5_rho_sd']:.3f} & {hm['shifted_mean']:.1f}$\\pm${hm['shifted_sd']:.1f} "
                f"& {hm['elites_mean']:.1f} & $p{{=}}{p_exact:.4f}$ \\\\"
            )
            rows.append(
                f"{TASK_META[t]['label']} & All-latent baseline "
                f"& {lat['w5_rho_mean']:.3f}$\\pm${lat['w5_rho_sd']:.3f} & {lat['shifted_mean']:.1f}$\\pm${lat['shifted_sd']:.1f} "
                f"& {lat['elites_mean']:.1f} & --- \\\\"
            )
        rows.extend([
            r"\midrule",
            r"\multicolumn{6}{l}{\textbf{Panel B: Terminal-value weight $\eta$ sweep on severe faults}} \\",
            "Category & Controller / Setting & " + " & ".join(TASK_META[t]["short"] for t in eta_tasks[:4]) + r" \\",
            r"\midrule",
        ])
        for cat, label, key in (
            ("Reference", "Nominal BC", "bc"),
            ("Reference", "Direct Takeover", "direct_takeover"),
            ("CalibQD", r"$\eta=0.00$ (\Cref{eq:horizon-norm})", "eta_0.00"),
            ("CalibQD", r"$\eta=0.25$", "eta_0.25"),
            ("CalibQD", r"$\eta=0.50$", "eta_0.50"),
            ("CalibQD", r"$\eta=1.00$", "eta_1.00"),
        ):
            vals = [eta_d[t]["summary"][key]["persistent_return"]["mean"] for t in eta_tasks[:4]]
            rows.append(
                f"{cat} & {label} & " + " & ".join(_fmt(v, 1) for v in vals) + r" \\"
            )
        tab = (
            "\\begin{table}[!htbp]\n\\centering\n"
            "\\caption{Extended ablations. Panel~A compares horizon-matched against all-latent spread on \\texttt{Walker2d-v5} and \\texttt{Hopper-v5}. Panel~B sweeps the stale terminal-value weight $\\eta$ on severe faults (\\texttt{actuator\\_0.7x}, \\texttt{mass\\_1.5x}, \\texttt{friction\\_0.5x}) alongside matched BC and Direct Takeover references.}\n"
            "\\label{tab:horizon-eta}\n\\footnotesize\n\\renewcommand{\\arraystretch}{0.96}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\setlength{\\tabcolsep}{3.0pt}\n"
            "\\begin{tabular}{@{}llcccc@{}}\n\\toprule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n"
        )
        (gen_dir / "tab_horizon_eta.tex").write_text(tab, encoding="utf-8")
        status["horizon_and_eta"] = {"status": "ok"}

    # 5. Pillar-1 offline QD calibration ablation (if present).
    qd_cal_p = causal_dir / "qd_calibration_ablation.json"
    if qd_cal_p.is_file():
        status["qd_calibration_ablation"] = {"status": "ok", "source": str(qd_cal_p)}

    return status


def generate_all(
    val_json: Path = DEFAULT_VAL_JSON,
    spot_json: Path = DEFAULT_SPOT_JSON,
    multiseed_dir: Path = DEFAULT_MULTISEED_DIR,
    ablations_dir: Path = DEFAULT_ABLATIONS_DIR,
    causal_dir: Path = DEFAULT_CAUSAL_DIR,
    gen_dir: Path = DEFAULT_GEN_DIR,
    fig_dir: Path = DEFAULT_FIG_DIR,
    verify_tex: Path | None = None,
    strict: bool = False,
) -> int:
    """Run full deterministic sync and print a concise reproducibility audit report."""
    gen_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    nonfinite_issues: list[str] = []

    # 1. Single-init validation (optional on fresh server runs where outputs/walker2d_validation is absent).
    if val_json.is_file() and spot_json.is_file():
        val_summary = sync_single_init_validation(val_json, spot_json, gen_dir, fig_dir)
        nonfinite_issues.extend(scan_nonfinite(val_summary, "single_init"))
    else:
        val_summary = {
            "status": "skipped_missing",
            "val_json": str(val_json),
            "spot_json": str(spot_json),
        }

    # 2. Multi-seed benchmark sweeps.
    task_analyses: dict[str, dict[str, Any]] = {}
    for t in TASK_ORDER:
        res_path = multiseed_dir / t / "results.json"
        if not res_path.is_file():
            continue
        raw = json.loads(res_path.read_text(encoding="utf-8"))
        nonfinite_issues.extend(scan_nonfinite(raw, f"raw.{t}"))
        task_analyses[t] = _analyze_task_multiseed(t, raw, task_dir=multiseed_dir / t)

    families = _compute_cross_task_families(task_analyses)
    pending_tasks = _write_multiseed_tables_and_plots(task_analyses, families, gen_dir, fig_dir)

    # 3. Controlled ablations (+ optional post-hoc switch-margin diagnostic).
    ablation_status = {
        "calibration_4tasks": _sync_ablation_calibration(ablations_dir, gen_dir),
        "decoupled_prior": _sync_ablation_decoupled_prior(ablations_dir, gen_dir),
        "horizon_and_beta": _sync_ablation_horizon_beta(ablations_dir, gen_dir, fig_dir),
        "adapted_niche_scoring": _sync_ablation_niche_scoring(ablations_dir, gen_dir, fig_dir),
        "posthoc_switch_gate": _sync_ablation_posthoc_switch(ablations_dir, gen_dir),
    }
    causal_status = _sync_causal_ablations(causal_dir, gen_dir) if causal_dir.is_dir() else {}

    # 4. Strip internal numpy arrays before writing summary JSON.
    clean_tasks = {
        t: {k: v for k, v in ta.items() if not k.startswith("_")}
        for t, ta in task_analyses.items()
    }
    nonfinite_issues.extend(scan_nonfinite(clean_tasks, "multiseed"))
    nonfinite_issues.extend(scan_nonfinite(families, "families"))

    pending_tex_files: dict[str, int] = {}
    for tex_f in sorted(gen_dir.glob("*.tex")):
        cnt = len(re.findall(r"\[PENDING\]|\\pending\{", tex_f.read_text(encoding="utf-8")))
        if cnt > 0:
            pending_tex_files[tex_f.name] = cnt

    tex_check = None
    if verify_tex is not None and verify_tex.is_file():
        bib_p = verify_tex.parent / "references.bib"
        tex_check = verify_tex_document(verify_tex, bib_p)

    audit = {
        "single_init_validation": val_summary,
        "multiseed_tasks_loaded": list(task_analyses.keys()),
        "multiseed_tasks_pending": pending_tasks,
        "multiseed": clean_tasks,
        "inference_families": families,
        "ablations": ablation_status,
        "causal_ablations": causal_status,
        "config_parity": check_config_parity(),
        "nonfinite_issues": nonfinite_issues,
        "pending_tex_files": pending_tex_files,
        "tex_check": tex_check,
    }
    (gen_dir / "sync_audit_summary.json").write_text(
        json.dumps(sanitize_json(audit), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )

    print("=== CalibQD Manuscript Sync Report ===")
    print(f"Generated dir : {gen_dir}")
    print(f"Figures dir   : {fig_dir}")
    if val_summary.get("status") == "skipped_missing":
        print("Single-init   : SKIPPED (validation JSONs not present in this checkout)")
    else:
        print(f"Single-init   : OK (n_test={val_summary['n_test']}, 9-shift CalibQD={val_summary['spot_shift_means']['calibqd']:.1f})")
    print(f"Multi-seed    : {len(task_analyses)}/{len(TASK_ORDER)} tasks loaded {list(task_analyses.keys())} | pending={pending_tasks}")
    abl_ok = [k for k, v in ablation_status.items() if v["status"] == "ok"]
    abl_pend = [k for k, v in ablation_status.items() if v["status"] != "ok"]
    print(f"Ablations     : {len(abl_ok)}/{len(ablation_status)} loaded {abl_ok} | pending={abl_pend}")
    print(f"Non-finite    : {len(nonfinite_issues)} issue(s)")
    print(f"Pending cells : {sum(pending_tex_files.values())} across {pending_tex_files}")
    if tex_check is not None:
        print(
            f"TeX check     : bib={tex_check['cited_keys']}/{tex_check['bib_keys']}, "
            f"uncited={len(tex_check['uncited_bib_keys'])}, missing={len(tex_check['missing_bib_keys'])}, "
            f"undef_refs={len(tex_check['undefined_refs'])}, pending={tex_check['pending_markers']}"
        )

    if nonfinite_issues:
        print("ERROR: Non-finite values detected:", nonfinite_issues[:10], file=sys.stderr)
        return 1
    if strict and (val_summary.get("status") == "skipped_missing" or pending_tasks or abl_pend or pending_tex_files):
        print("ERROR: --strict failed because pending artifacts remain.", file=sys.stderr)
        return 1
    if strict and tex_check is not None and (
        tex_check["missing_bib_keys"]
        or tex_check["uncited_bib_keys"]
        or tex_check["undefined_refs"]
        or tex_check["pending_markers"] > 0
    ):
        print("ERROR: --strict failed TeX integrity check.", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synchronize CalibQD JSON outputs into LaTeX tables and plot data.")
    parser.add_argument("--val-json", type=Path, default=DEFAULT_VAL_JSON)
    parser.add_argument("--spot-json", type=Path, default=DEFAULT_SPOT_JSON)
    parser.add_argument("--multiseed-dir", type=Path, default=DEFAULT_MULTISEED_DIR)
    parser.add_argument("--ablations-dir", type=Path, default=DEFAULT_ABLATIONS_DIR)
    parser.add_argument("--causal-dir", type=Path, default=DEFAULT_CAUSAL_DIR)
    parser.add_argument("--gen-dir", type=Path, default=DEFAULT_GEN_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--verify-tex", type=Path, default=ROOT / "manuscript" / "main.tex")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any NaN, pending cell, or TeX issue exists.")
    args = parser.parse_args(argv)
    return generate_all(
        val_json=args.val_json,
        spot_json=args.spot_json,
        multiseed_dir=args.multiseed_dir,
        ablations_dir=args.ablations_dir,
        causal_dir=args.causal_dir,
        gen_dir=args.gen_dir,
        fig_dir=args.fig_dir,
        verify_tex=args.verify_tex,
        strict=args.strict,
    )


if __name__ == "__main__":
    raise SystemExit(main())
