#!/usr/bin/env bash
# Bootstrap Python .venv, PyTorch (CPU or CUDA), CalibQD editable install, and Minari cache pre-download.
# Usage: bash scripts/linux/setup_env.sh [--cpu|--cuda cu124] [--skip-tests] [--prefetch-datasets]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

TORCH_MODE="auto"
CUDA_TAG="cu124"
SKIP_TESTS=0
PREFETCH=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cpu) TORCH_MODE="cpu"; shift ;;
        --cuda) TORCH_MODE="cuda"; CUDA_TAG="${2:-cu124}"; shift 2 ;;
        --skip-tests) SKIP_TESTS=1; shift ;;
        --prefetch-datasets) PREFETCH=1; shift ;;
        -h|--help)
            echo "Usage: $0 [--cpu|--cuda cu124] [--skip-tests] [--prefetch-datasets]"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ "${TORCH_MODE}" == "auto" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        TORCH_MODE="cuda"
    else
        TORCH_MODE="cpu"
    fi
fi

echo "[setup] Repo: ${REPO_ROOT} | PyTorch backend: ${TORCH_MODE} (${CUDA_TAG})"

if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] python3 is required (Python >= 3.10)." >&2
    exit 1
fi

if [[ ! -d "${REPO_ROOT}/.venv" ]]; then
    if command -v uv >/dev/null 2>&1; then
        uv venv "${REPO_ROOT}/.venv"
    else
        python3 -m venv "${REPO_ROOT}/.venv"
    fi
fi

# shellcheck disable=SC1091
source "${REPO_ROOT}/.venv/bin/activate"
python -m pip install --upgrade pip wheel setuptools

if [[ "${TORCH_MODE}" == "cpu" ]]; then
    pip install torch --index-url https://download.pytorch.org/whl/cpu
else
    pip install torch --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
fi

pip install -e ".[dev,env]"

python -c "
import torch, mujoco, minari, ribs, calibqd
print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())
print('MuJoCo:', mujoco.__version__, '| Minari:', minari.__version__)
"

# Verify core isolation (conformal + qd must never import mujoco/minari)
python -c "
import sys
sys.modules['mujoco'] = None
sys.modules['minari'] = None
from calibqd.conformal import MondrianEnsembleCalibrator
from calibqd.qd import UncertaintyCMAMAE
print('ISOLATION_OK')
"

if [[ "${SKIP_TESTS}" -eq 0 ]]; then
    pytest tests/test_core.py -q --tb=short -x
fi

if [[ "${PREFETCH}" -eq 1 ]]; then
    echo "[setup] Prefetching Minari datasets into outputs/dataset_cache ..."
    mkdir -p outputs/dataset_cache
    python -c "
import json
from pathlib import Path
from calibqd.datasets import load_minari_episodes
cfg = json.loads(Path('configs/positive_eval_locked.json').read_text(encoding='utf-8'))
for task, ds_ids in cfg['datasets'].items():
    print('Loading', task, ds_ids)
    eps, env_id, _ = load_minari_episodes(ds_ids, task=task, cache_dir=Path('outputs/dataset_cache'))
    print(f'  {task}: {len(eps)} episodes ({env_id})')
"
fi

echo "[setup] Done. Next: bash scripts/linux/launch_benchmark.sh --smoke"
