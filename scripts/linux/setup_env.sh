#!/usr/bin/env bash
# Bootstrap Python 3.12+ .venv, PyTorch (CPU or CUDA), CalibQD editable install, and Minari cache pre-download.
# Usage: bash scripts/linux/setup_env.sh [--cpu|--cuda cu124] [--skip-tests] [--prefetch-datasets]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

CALIBQD_CONFIG="${CALIBQD_CONFIG:-configs/positive_eval_locked.json}"
CALIBQD_CACHE_DIR="${CALIBQD_CACHE_DIR:-outputs/dataset_cache}"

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

find_python312() {
    local cand
    for cand in python3.12 python3.13 python3; do
        if command -v "${cand}" >/dev/null 2>&1; then
            if "${cand}" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)" 2>/dev/null; then
                echo "${cand}"
                return 0
            fi
        fi
    done
    return 1
}

if [[ ! -d "${REPO_ROOT}/.venv" ]]; then
    if command -v uv >/dev/null 2>&1; then
        uv venv --seed --python 3.12 "${REPO_ROOT}/.venv"
    else
        PY_BIN="$(find_python312 || true)"
        if [[ -z "${PY_BIN}" ]]; then
            echo "[ERROR] Python >= 3.12 is required (pyproject.toml: requires-python >= 3.12)." >&2
            echo "        Install uv (curl -LsSf https://astral.sh/uv/install.sh | sh) or Python 3.12, then re-run." >&2
            exit 1
        fi
        "${PY_BIN}" -m venv "${REPO_ROOT}/.venv"
    fi
fi

# shellcheck disable=SC1091
source "${REPO_ROOT}/.venv/bin/activate"
python -c "import sys; assert sys.version_info >= (3, 12), f'Expected Python >= 3.12, got {sys.version}'"
python -m pip install --upgrade pip wheel setuptools

if [[ "${TORCH_MODE}" == "cpu" ]]; then
    pip install torch --index-url https://download.pytorch.org/whl/cpu
else
    pip install torch --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
fi

pip install -e ".[mujoco,dev]"

python -c "
import torch, mujoco, minari, gymnasium, gymnasium_robotics, ribs, scipy, calibqd
print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())
print('MuJoCo:', mujoco.__version__, '| Minari:', minari.__version__, '| Gymnasium:', gymnasium.__version__)
print('pyribs:', ribs.__version__, '| SciPy:', scipy.__version__)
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

calibqd check-env
calibqd verify-config --config "${CALIBQD_CONFIG}" >/dev/null
echo "[setup] Locked config verified: ${CALIBQD_CONFIG}"

if [[ "${SKIP_TESTS}" -eq 0 ]]; then
    pytest tests/test_core.py -q --tb=short -x
fi

if [[ "${PREFETCH}" -eq 1 ]]; then
    echo "[setup] Prefetching Minari datasets into ${CALIBQD_CACHE_DIR} (horizon-matched cache key) ..."
    mkdir -p "${CALIBQD_CACHE_DIR}"
    CALIBQD_CONFIG="${CALIBQD_CONFIG}" CALIBQD_CACHE_DIR="${CALIBQD_CACHE_DIR}" python -c "
import json, os
from pathlib import Path
from calibqd.datasets import load_minari_episodes
cfg = json.loads(Path(os.environ['CALIBQD_CONFIG']).read_text(encoding='utf-8'))
cache_dir = Path(os.environ['CALIBQD_CACHE_DIR'])
gamma = float(cfg['world_model']['gamma'])
horizon = int(cfg['world_model']['horizon'])
for task, ds_ids in cfg['datasets'].items():
    print(f'Loading {task} (gamma={gamma}, min_episode_length={horizon}): {ds_ids}', flush=True)
    eps, env_id, _ = load_minari_episodes(
        ds_ids,
        task=task,
        gamma=gamma,
        min_episode_length=horizon,
        cache_dir=cache_dir,
    )
    print(f'  {task}: {len(eps)} episodes ({env_id})', flush=True)
"
fi

echo "[setup] Done. Next: bash scripts/linux/launch_benchmark.sh --smoke"
