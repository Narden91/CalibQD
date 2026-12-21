"""Reproducible command-line interface for environment checks and config validation."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import sys
from pathlib import Path
from typing import Any

from calibqd.config import CalibQDConfig

_OPTIONAL_MUJOCO_PACKAGES = ("minari", "gymnasium", "mujoco")


def _package_status(package_name: str) -> dict[str, Any]:
    installed = importlib.util.find_spec(package_name) is not None
    if not installed:
        return {"installed": False, "version": None}
    try:
        version = importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {"installed": True, "version": version}


def collect_env_info() -> dict[str, Any]:
    """Collect runtime Python, PyTorch, CUDA, pyribs, and optional MuJoCo package status."""
    import torch

    cuda_available = bool(torch.cuda.is_available())
    cuda_device = torch.cuda.get_device_name(0) if cuda_available else "cpu"
    ribs_info = _package_status("ribs")
    optional_mujoco = {pkg: _package_status(pkg) for pkg in _OPTIONAL_MUJOCO_PACKAGES}

    return {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_device": cuda_device,
        "ribs_version": ribs_info["version"],
        "optional_mujoco": optional_mujoco,
        "mujoco_extra_installed": all(
            entry["installed"] for entry in optional_mujoco.values()
        ),
    }


def _cmd_check_env() -> int:
    print(json.dumps(collect_env_info(), indent=2))
    return 0


def _cmd_verify_config(config_path: str) -> int:
    path = Path(config_path)
    if not path.is_file():
        print(f"Error: config file not found: {path}", file=sys.stderr)
        return 1
    try:
        cfg = CalibQDConfig.from_json(path)
        serialized = json.dumps(cfg.to_dict(), indent=2, allow_nan=False)
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        print(f"Error: invalid CalibQDConfig in {path}: {exc}", file=sys.stderr)
        return 1

    print(serialized)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="calibqd",
        description="CalibQD environment and configuration verification CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "check-env",
        help="Print Python, PyTorch, CUDA, pyribs, and optional [mujoco] package status.",
    )

    verify_parser = subparsers.add_parser(
        "verify-config",
        help="Validate a CalibQDConfig JSON file and print normalized settings.",
    )
    verify_parser.add_argument(
        "--config",
        required=True,
        help="Path to the CalibQD JSON configuration file.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "check-env":
        return _cmd_check_env()
    if args.command == "verify-config":
        return _cmd_verify_config(args.config)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
