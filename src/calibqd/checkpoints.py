"""Atomic, config-hashed stage checkpoint I/O for CalibQD pipelines and ablations.

This downstream module orchestrates persistence across the lower-triangular DAG:
  Stage 2 (World Model) -> Stage 3a (Calibrators) & Stage 3b (BC Priors)
  -> Stage 4 (QD Archive) -> Stage 5 (Distilled Latent Actor).

Never import this module from ``calibqd.conformal`` or ``calibqd.qd`` so core
conformal and QD utilities remain free of optional dependencies and torch I/O.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from calibqd.config import CalibQDConfig
from calibqd.conformal import MondrianEnsembleCalibrator
from calibqd.policy import BaseBCPolicy, LatentActor
from calibqd.qd import PolicySpec
from calibqd.world_model import ValueEnsemble, WorldModelConfig

CHECKPOINT_SCHEMA_VERSION: int = 1

_DEFAULT_NOM_BC_TOP_QUANTILE: float = 0.20
_DEFAULT_NOM_BC_MAX_SAMPLES: int = 100_000
_DEFAULT_NOM_BC_HIDDEN_DIM: int = 256
_DEFAULT_NOM_BC_EPOCHS: int = 40
_DEFAULT_NOM_BC_BATCH_SIZE: int = 512
_DEFAULT_PRIOR_BC_MAX_SAMPLES: int = 50_000
_DEFAULT_PRIOR_BC_HIDDEN_DIM: int = 128
_DEFAULT_PRIOR_BC_EPOCHS: int = 20
_DEFAULT_PRIOR_BC_BATCH_SIZE: int = 512
_DEFAULT_QD_START_STATES_COUNT: int = 4
_DEFAULT_POLICY_HIDDEN_DIM: int = 8
_DEFAULT_POLICY_ACTION_SCALE: float = 1.0
_DEFAULT_DISTILL_MAX_STATES: int = 20_000
_DEFAULT_WM_VAL_FRAC: float = 0.10


def sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy scalars, arrays, and non-finite floats to strict JSON-safe values."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


def _canonicalize_for_json(obj: Any) -> Any:
    """Convert nested mappings/sequences/scalars to strict JSON-safe canonical objects."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if math.isnan(val):
            raise ValueError("NaN values are not allowed in checkpoint fingerprints or metadata.")
        if math.isinf(val):
            return "inf" if val > 0.0 else "-inf"
        return val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [_canonicalize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _canonicalize_for_json(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_for_json(v) for v in obj]
    return obj


def stage_fingerprint(payload: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint for a stage configuration payload."""
    canonical = _canonicalize_for_json({"schema": CHECKPOINT_SCHEMA_VERSION, "payload": payload})
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any], *, sanitize: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prepared = sanitize_json(payload) if sanitize else _canonicalize_for_json(payload)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            json.dump(prepared, fh, indent=2, sort_keys=not sanitize, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return path


def compute_stage_fingerprints(
    *,
    task: str,
    dataset_ids: Sequence[str],
    cfg_seed: CalibQDConfig,
    splits_cfg: Mapping[str, float],
    seed: int,
    action_dim: int,
    max_episodes: int | None = None,
    uncertainty_source: str = "rms",
    priors_cfg: Mapping[str, Any] | None = None,
    wm_train_eps: Sequence[Any] | None = None,
    descriptor_fn: Any = None,
) -> tuple[dict[str, str], PolicySpec]:
    """Compute canonical SHA-256 stage fingerprints shared across benchmark, ablation, and profiling scripts."""
    h = cfg_seed.world_model.horizon
    gamma = cfg_seed.world_model.gamma
    train_frac = float(splits_cfg.get("train_frac", 0.80))
    cal_frac = float(splits_cfg.get("cal_frac", 0.15))
    has_anchor = bool(cfg_seed.world_model.use_state_delta_anchor)
    cal_sources: tuple[str, ...] = ("value", "state_delta", "max", "rms") if has_anchor else ("value",)
    p_cfg = priors_cfg or {}
    wm_val_frac = float(p_cfg.get("wm_val_frac", _DEFAULT_WM_VAL_FRAC))
    nom_top_q = float(p_cfg.get("nom_bc_top_quantile", _DEFAULT_NOM_BC_TOP_QUANTILE))
    nom_max_samples = int(p_cfg.get("nom_bc_max_samples", _DEFAULT_NOM_BC_MAX_SAMPLES))
    nom_hidden_dim = int(p_cfg.get("nom_bc_hidden_dim", _DEFAULT_NOM_BC_HIDDEN_DIM))
    nom_epochs = int(p_cfg.get("nom_bc_epochs", _DEFAULT_NOM_BC_EPOCHS))
    nom_batch_size = int(p_cfg.get("nom_bc_batch_size", _DEFAULT_NOM_BC_BATCH_SIZE))
    prior_max_samples = int(p_cfg.get("prior_bc_max_samples", _DEFAULT_PRIOR_BC_MAX_SAMPLES))
    prior_hidden_dim = int(p_cfg.get("prior_bc_hidden_dim", _DEFAULT_PRIOR_BC_HIDDEN_DIM))
    prior_epochs = int(p_cfg.get("prior_bc_epochs", _DEFAULT_PRIOR_BC_EPOCHS))
    prior_batch_size = int(p_cfg.get("prior_bc_batch_size", _DEFAULT_PRIOR_BC_BATCH_SIZE))
    prior_return_beta = float(p_cfg.get("prior_return_weighted_beta", 0.0))
    cond_decouple_cov = float(p_cfg.get("conditional_decouple_coverage", 1.0))
    prior_use_raw = bool(p_cfg.get("prior_use_raw_state", False))
    qd_start_states_count = int(p_cfg.get("qd_start_states_count", _DEFAULT_QD_START_STATES_COUNT))
    qd_use_mid_states = bool(p_cfg.get("use_mid_states", False))
    qd_mid_states_count = int(p_cfg.get("qd_mid_states_count", qd_start_states_count))
    horizon_matched_desc_ranges = bool(p_cfg.get("horizon_matched_desc_ranges", False))
    policy_hidden_dim = int(p_cfg.get("policy_hidden_dim", _DEFAULT_POLICY_HIDDEN_DIM))
    policy_action_scale = float(p_cfg.get("policy_action_scale", _DEFAULT_POLICY_ACTION_SCALE))
    distill_max_states = int(p_cfg.get("distill_max_states", _DEFAULT_DISTILL_MAX_STATES))

    fp_data = stage_fingerprint(
        {
            "stage": "data",
            "task": task,
            "dataset_ids": list(dataset_ids),
            "max_episodes": max_episodes,
            "min_episode_length": h,
            "gamma": gamma,
            "splits": {"train_frac": train_frac, "cal_frac": cal_frac, "wm_val_frac": wm_val_frac},
            "seed": seed,
        }
    )
    fp_wm = stage_fingerprint(
        {
            "stage": "world_model",
            "upstream": fp_data,
            "world_model": asdict(cfg_seed.world_model),
            "train_wm": {
                "batch_size": cfg_seed.train.batch_size,
                "epochs": cfg_seed.train.epochs,
                "steps_per_epoch": cfg_seed.train.steps_per_epoch,
                "lr": cfg_seed.train.lr,
                "weight_decay": cfg_seed.train.weight_decay,
                "grad_clip": cfg_seed.train.grad_clip,
                "val_batches": cfg_seed.train.val_batches,
                "patience": cfg_seed.train.patience,
            },
            "train_sampler_seed": seed + 1,
            "val_sampler_seed": seed + 2,
            "wm_train_seed": seed,
        }
    )
    fp_cal = stage_fingerprint(
        {
            "stage": "calibrators",
            "upstream": fp_wm,
            "conformal": asdict(cfg_seed.conformal),
            "cal_rng_seed": seed + 3,
            "sources": list(cal_sources),
            "val_fitted_preprocessing": True,
            "mc_targets_for_horizon": True,
        }
    )
    fp_priors = stage_fingerprint(
        {
            "stage": "priors",
            "upstream": fp_wm,
            "nom_top_quantile": nom_top_q,
            "nom_max_samples": nom_max_samples,
            "nom_sample_seed": seed + 7,
            "nom_hidden_dim": nom_hidden_dim,
            "nom_epochs": nom_epochs,
            "nom_batch_size": nom_batch_size,
            "nom_train_seed": seed,
            "nom_use_raw_state": True,
            "nom_cosine_lr": True,
            "nom_fit_obs_norm_from_data": True,
            "prior_max_samples": prior_max_samples,
            "prior_sample_seed": seed + 17,
            "prior_hidden_dim": prior_hidden_dim,
            "prior_epochs": prior_epochs,
            "prior_batch_size": prior_batch_size,
            "prior_train_seed": seed + 1,
            "prior_use_raw_state": prior_use_raw,
            **(
                {"prior_return_weighted_beta": prior_return_beta}
                if prior_return_beta > 0.0
                else {}
            ),
            **(
                {"conditional_decouple_coverage": cond_decouple_cov}
                if cond_decouple_cov < 1.0
                else {}
            ),
        }
    )
    residual_scale = float(getattr(cfg_seed.qd, "residual_scale", 0.5))
    policy_spec = PolicySpec(
        cfg_seed.world_model.latent_dim,
        policy_hidden_dim,
        action_dim,
        action_scale=policy_action_scale,
        residual_scale=residual_scale,
    )
    qd_cfg_eff = cfg_seed.qd
    if qd_cfg_eff.auto_desc_ranges and wm_train_eps is not None:
        from calibqd.datasets import compute_train_desc_ranges

        if horizon_matched_desc_ranges and descriptor_fn is not None:
            fitted_ranges = compute_train_desc_ranges(
                wm_train_eps,
                horizon=h,
                descriptor_fn=descriptor_fn,
                rng=np.random.default_rng(seed + 19),
            )
        else:
            fitted_ranges = compute_train_desc_ranges(wm_train_eps)
        qd_cfg_eff = replace(qd_cfg_eff, desc_ranges=fitted_ranges)
    mid_states_fp = {"count": qd_mid_states_count, "seed": seed + 9} if qd_use_mid_states else None
    fp_archive = stage_fingerprint(
        {
            "stage": "archive",
            "upstream_wm": fp_wm,
            "upstream_cal": fp_cal,
            "upstream_priors": fp_priors,
            "uncertainty_source": uncertainty_source,
            "qd": asdict(qd_cfg_eff),
            "horizon": h,
            "start_states_count": qd_start_states_count,
            "start_states_seed": seed + 8,
            "policy_spec": asdict(policy_spec),
            "qd_seed": seed,
            "unpenalized": False,
            "threshold_min": None,
            "require_state_anchor": has_anchor,
            "mid_states": mid_states_fp,
        }
    )
    fp_actor = stage_fingerprint(
        {
            "stage": "actor",
            "upstream_archive": fp_archive,
            "upstream_priors": fp_priors,
            "actor_hidden_dim": cfg_seed.world_model.hidden_dim,
            "residual_scale": policy_spec.residual_scale,
            "distill_max_states": distill_max_states,
            "distill_sample_seed": seed + 6,
            "distill_train_seed": seed,
            "train_distill": {
                "distill_epochs": cfg_seed.train.distill_epochs,
                "distill_steps_per_epoch": cfg_seed.train.distill_steps_per_epoch,
                "distill_batch_size": cfg_seed.train.distill_batch_size,
                "distill_lr": cfg_seed.train.distill_lr,
                "weight_decay": cfg_seed.train.weight_decay,
                "grad_clip": cfg_seed.train.grad_clip,
                "val_batches": cfg_seed.train.val_batches,
            },
        }
    )
    fp_td3bc = stage_fingerprint(
        {
            "stage": "td3bc",
            "upstream": fp_wm,
            "max_samples": nom_max_samples,
            "sample_seed": seed + 41,
            "hidden_dim": nom_hidden_dim,
            "num_steps": 15_000,
            "batch_size": nom_batch_size,
            "train_seed": seed,
        }
    )
    return (
        {
            "data": fp_data,
            "world_model": fp_wm,
            "calibrators": fp_cal,
            "priors": fp_priors,
            "archive": fp_archive,
            "actor": fp_actor,
            "td3bc": fp_td3bc,
        },
        policy_spec,
    )


def _atomic_torch_save(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return path


def _atomic_savez(path: Path, arrays: Mapping[str, np.ndarray]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            np.savez(fh, **dict(arrays))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return path


def _cpu_state_dict(module: nn.Module) -> dict[str, Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


# ---------------------------------------------------------------------------
# Stage 2: World Model (ValueEnsemble + train-only normalizers + anchor)
# ---------------------------------------------------------------------------


def save_world_model_stage(
    stage_dir: Path,
    world_model: ValueEnsemble,
    fingerprint: str,
    metadata: Mapping[str, Any] | None = None,
    *,
    mirror_path: Path | None = None,
    write_primary: bool = True,
) -> Path:
    """Atomically save Stage-2 ValueEnsemble compatible with both stage loaders and load_checkpoint."""
    payload = {
        "checkpoint_schema": CHECKPOINT_SCHEMA_VERSION,
        "fingerprint": str(fingerprint),
        "metadata": _canonicalize_for_json(dict(metadata or {})),
        "state_dim": int(world_model.state_dim),
        "action_dim": int(world_model.action_dim),
        "desc_dim": int(world_model.desc_dim),
        "aux_dim": int(world_model.aux_dim),
        "config": asdict(world_model.config),
        "state_dict": _cpu_state_dict(world_model),
    }
    target = Path(stage_dir) / "world_model.pt"
    if write_primary:
        _atomic_torch_save(target, payload)
    if mirror_path is not None:
        mirror = Path(mirror_path)
        if not write_primary or mirror.resolve() != target.resolve():
            _atomic_torch_save(mirror, payload)
    return target


def load_world_model_stage(
    stage_dir: Path,
    expected_fingerprint: str,
    device: torch.device,
) -> ValueEnsemble | None:
    """Load Stage-2 ValueEnsemble if present and matching expected_fingerprint, else return None."""
    target = Path(stage_dir) / "world_model.pt"
    if not target.is_file():
        return None
    target_device = torch.device(device)
    try:
        payload = torch.load(target, map_location=target_device, weights_only=True)
        if (
            not isinstance(payload, Mapping)
            or payload.get("checkpoint_schema") != CHECKPOINT_SCHEMA_VERSION
            or payload.get("fingerprint") != expected_fingerprint
        ):
            return None
        cfg = WorldModelConfig(**payload["config"])
        model = ValueEnsemble(
            state_dim=int(payload["state_dim"]),
            action_dim=int(payload["action_dim"]),
            desc_dim=int(payload["desc_dim"]),
            aux_dim=int(payload["aux_dim"]),
            config=cfg,
        )
        model.load_state_dict(payload["state_dict"])
        model.to(target_device)
        model.eval()
        return model
    except (OSError, RuntimeError, KeyError, TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Stage 3a: Calibrators (pure NumPy/JSON, all uncertainty sources)
# ---------------------------------------------------------------------------


def save_calibrators_stage(
    stage_dir: Path,
    calibrators: Mapping[str, MondrianEnsembleCalibrator],
    fingerprint: str,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save Stage-3a MondrianEnsembleCalibrator dict as pure JSON."""
    payload = {
        "checkpoint_schema": CHECKPOINT_SCHEMA_VERSION,
        "fingerprint": str(fingerprint),
        "metadata": _canonicalize_for_json(dict(metadata or {})),
        "calibrators": {src: cal.to_dict() for src, cal in sorted(calibrators.items())},
    }
    return _atomic_write_json(Path(stage_dir) / "calibrators.json", payload)


def load_calibrators_stage(
    stage_dir: Path,
    expected_fingerprint: str,
) -> dict[str, MondrianEnsembleCalibrator] | None:
    """Load Stage-3a calibrators if present and matching expected_fingerprint, else return None."""
    target = Path(stage_dir) / "calibrators.json"
    if not target.is_file():
        return None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        if (
            not isinstance(payload, Mapping)
            or payload.get("checkpoint_schema") != CHECKPOINT_SCHEMA_VERSION
            or payload.get("fingerprint") != expected_fingerprint
        ):
            return None
        cals_raw = payload.get("calibrators")
        if not isinstance(cals_raw, Mapping) or not cals_raw:
            return None
        return {str(src): MondrianEnsembleCalibrator.from_dict(c_dict) for src, c_dict in cals_raw.items()}
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------
# Stage 3b: Decoupled BC Priors (pi_nom and pi_prior)
# ---------------------------------------------------------------------------


def _serialize_base_policy(policy: BaseBCPolicy) -> dict[str, Any]:
    first_linear = policy.net[0]
    if not isinstance(first_linear, nn.Linear):
        raise TypeError("Expected BaseBCPolicy.net[0] to be nn.Linear.")
    return {
        "latent_dim": int(policy.latent_dim),
        "action_dim": int(policy.action_dim),
        "hidden_dim": int(first_linear.out_features),
        "action_scale": float(policy.action_scale),
        "state_dim": None if policy.state_dim is None else int(policy.state_dim),
        "uses_raw_state": bool(policy.uses_raw_state),
        "state_dict": _cpu_state_dict(policy),
    }


def _deserialize_base_policy(data: Mapping[str, Any], device: torch.device) -> BaseBCPolicy:
    state_dim = data.get("state_dim")
    policy = BaseBCPolicy(
        latent_dim=int(data["latent_dim"]),
        action_dim=int(data["action_dim"]),
        hidden_dim=int(data["hidden_dim"]),
        action_scale=float(data["action_scale"]),
        state_dim=None if state_dim is None else int(state_dim),
    )
    policy.load_state_dict(data["state_dict"])
    policy.to(device)
    policy.eval()
    return policy


def save_priors_stage(
    stage_dir: Path,
    nominal_policy: BaseBCPolicy,
    prior_policy: BaseBCPolicy,
    fingerprint: str,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save Stage-3b decoupled nominal and prior BC policies."""
    payload = {
        "checkpoint_schema": CHECKPOINT_SCHEMA_VERSION,
        "fingerprint": str(fingerprint),
        "metadata": _canonicalize_for_json(dict(metadata or {})),
        "nominal_policy": _serialize_base_policy(nominal_policy),
        "prior_policy": _serialize_base_policy(prior_policy),
    }
    return _atomic_torch_save(Path(stage_dir) / "priors.pt", payload)


def load_priors_stage(
    stage_dir: Path,
    expected_fingerprint: str,
    device: torch.device,
) -> tuple[BaseBCPolicy, BaseBCPolicy] | None:
    """Load Stage-3b (nominal_policy, prior_policy) if matching fingerprint, else None."""
    target = Path(stage_dir) / "priors.pt"
    if not target.is_file():
        return None
    target_device = torch.device(device)
    try:
        payload = torch.load(target, map_location=target_device, weights_only=True)
        if (
            not isinstance(payload, Mapping)
            or payload.get("checkpoint_schema") != CHECKPOINT_SCHEMA_VERSION
            or payload.get("fingerprint") != expected_fingerprint
        ):
            return None
        nom = _deserialize_base_policy(payload["nominal_policy"], target_device)
        prior = _deserialize_base_policy(payload["prior_policy"], target_device)
        return nom, prior
    except (OSError, RuntimeError, KeyError, TypeError, ValueError):
        return None


def save_td3bc_stage(
    stage_dir: Path,
    td3bc_policy: BaseBCPolicy,
    fingerprint: str,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save a cached offline TD3+BC baseline policy."""
    payload = {
        "checkpoint_schema": CHECKPOINT_SCHEMA_VERSION,
        "fingerprint": str(fingerprint),
        "metadata": _canonicalize_for_json(dict(metadata or {})),
        "td3bc_policy": _serialize_base_policy(td3bc_policy),
    }
    return _atomic_torch_save(Path(stage_dir) / "td3bc.pt", payload)


def load_td3bc_stage(
    stage_dir: Path,
    expected_fingerprint: str,
    device: torch.device,
) -> BaseBCPolicy | None:
    """Load cached TD3+BC policy if matching fingerprint, else None."""
    target = Path(stage_dir) / "td3bc.pt"
    if not target.is_file():
        return None
    target_device = torch.device(device)
    try:
        payload = torch.load(target, map_location=target_device, weights_only=True)
        if (
            not isinstance(payload, Mapping)
            or payload.get("checkpoint_schema") != CHECKPOINT_SCHEMA_VERSION
            or payload.get("fingerprint") != expected_fingerprint
        ):
            return None
        return _deserialize_base_policy(payload["td3bc_policy"], target_device)
    except (OSError, RuntimeError, KeyError, TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Stage 4: QD Archive (pure NumPy .npz + JSON metadata commit marker)
# ---------------------------------------------------------------------------


def save_archive_stage(
    stage_dir: Path,
    solutions: np.ndarray,
    descriptors: np.ndarray,
    objectives: np.ndarray,
    bc_descriptor: np.ndarray,
    policy_spec: PolicySpec,
    fingerprint: str,
    qd_history: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save Stage-4 QD archive arrays (.npz) and metadata commit marker (.json)."""
    root = Path(stage_dir)
    _atomic_savez(
        root / "archive.npz",
        {
            "solutions": np.asarray(solutions, dtype=np.float64),
            "descriptors": np.asarray(descriptors, dtype=np.float64),
            "objectives": np.asarray(objectives, dtype=np.float64),
            "bc_descriptor": np.asarray(bc_descriptor, dtype=np.float32).reshape(-1),
        },
    )
    meta_payload = {
        "checkpoint_schema": CHECKPOINT_SCHEMA_VERSION,
        "fingerprint": str(fingerprint),
        "policy_spec": asdict(policy_spec),
        "num_elites": int(np.asarray(solutions).shape[0]),
        "qd_history": _canonicalize_for_json(dict(qd_history or {})),
        "metadata": _canonicalize_for_json(dict(metadata or {})),
    }
    return _atomic_write_json(root / "archive_meta.json", meta_payload)


def load_archive_stage(
    stage_dir: Path,
    expected_fingerprint: str,
) -> dict[str, Any] | None:
    """Load Stage-4 QD archive if both archive_meta.json and archive.npz match fingerprint."""
    root = Path(stage_dir)
    meta_path = root / "archive_meta.json"
    npz_path = root / "archive.npz"
    if not (meta_path.is_file() and npz_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            not isinstance(meta, Mapping)
            or meta.get("checkpoint_schema") != CHECKPOINT_SCHEMA_VERSION
            or meta.get("fingerprint") != expected_fingerprint
        ):
            return None
        spec = PolicySpec(**meta["policy_spec"])
        with np.load(npz_path, allow_pickle=False) as data:
            solutions = np.asarray(data["solutions"], dtype=np.float64).copy()
            descriptors = np.asarray(data["descriptors"], dtype=np.float64).copy()
            objectives = np.asarray(data["objectives"], dtype=np.float64).copy()
            bc_descriptor = np.asarray(data["bc_descriptor"], dtype=np.float32).reshape(-1).copy()
        if solutions.shape[0] != int(meta["num_elites"]):
            return None
        return {
            "solutions": solutions,
            "descriptors": descriptors,
            "objectives": objectives,
            "bc_descriptor": bc_descriptor,
            "policy_spec": spec,
            "qd_history": dict(meta.get("qd_history", {})),
            "metadata": dict(meta.get("metadata", {})),
        }
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------
# Stage 5: Distilled LatentActor + archive_descriptors
# ---------------------------------------------------------------------------


def save_actor_stage(
    stage_dir: Path,
    actor: LatentActor,
    archive_descriptors: Tensor,
    fingerprint: str,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save Stage-5 distilled LatentActor weights and archive descriptors."""
    first_linear = actor.net[0]
    if not isinstance(first_linear, nn.Linear):
        raise TypeError("Expected LatentActor.net[0] to be nn.Linear.")
    # Exclude frozen base_policy weights (saved in Stage 3b) to avoid duplication and drift.
    actor_state = {
        k: v.detach().cpu().clone()
        for k, v in actor.state_dict().items()
        if not k.startswith("base_policy.")
    }
    payload = {
        "checkpoint_schema": CHECKPOINT_SCHEMA_VERSION,
        "fingerprint": str(fingerprint),
        "metadata": _canonicalize_for_json(dict(metadata or {})),
        "latent_dim": int(actor.latent_dim),
        "desc_dim": int(actor.desc_dim),
        "action_dim": int(actor.action_dim),
        "hidden_dim": int(first_linear.out_features),
        "action_scale": float(actor.action_scale),
        "residual_scale": float(actor.residual_scale),
        "has_base_policy": actor.base_policy is not None,
        "actor_state_dict": actor_state,
        "archive_descriptors": archive_descriptors.detach().cpu().to(dtype=torch.float32).clone(),
    }
    return _atomic_torch_save(Path(stage_dir) / "actor.pt", payload)


def load_actor_stage(
    stage_dir: Path,
    expected_fingerprint: str,
    device: torch.device,
    base_policy: nn.Module | None = None,
) -> tuple[LatentActor, Tensor] | None:
    """Load Stage-5 (LatentActor, archive_descriptors) if matching expected_fingerprint."""
    target = Path(stage_dir) / "actor.pt"
    if not target.is_file():
        return None
    target_device = torch.device(device)
    try:
        payload = torch.load(target, map_location=target_device, weights_only=True)
        if (
            not isinstance(payload, Mapping)
            or payload.get("checkpoint_schema") != CHECKPOINT_SCHEMA_VERSION
            or payload.get("fingerprint") != expected_fingerprint
        ):
            return None
        if bool(payload.get("has_base_policy", False)) and base_policy is None:
            return None
        actor = LatentActor(
            latent_dim=int(payload["latent_dim"]),
            desc_dim=int(payload["desc_dim"]),
            action_dim=int(payload["action_dim"]),
            hidden_dim=int(payload["hidden_dim"]),
            action_scale=float(payload["action_scale"]),
            base_policy=base_policy,
            residual_scale=float(payload["residual_scale"]),
        ).to(target_device)

        saved_state = payload["actor_state_dict"]
        expected_keys = {k for k in actor.state_dict() if not k.startswith("base_policy.")}
        if set(saved_state.keys()) != expected_keys:
            return None
        full_state = dict(actor.state_dict())
        full_state.update(saved_state)
        actor.load_state_dict(full_state, strict=True)
        actor.eval()

        archive_descs = payload["archive_descriptors"].to(device=target_device, dtype=torch.float32)
        return actor, archive_descs
    except (OSError, RuntimeError, KeyError, TypeError, ValueError):
        return None
