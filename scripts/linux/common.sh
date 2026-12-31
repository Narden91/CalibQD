#!/usr/bin/env bash
# Shared configuration and helpers for CalibQD Linux server runs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export CALIBQD_CONFIG="${CALIBQD_CONFIG:-configs/positive_eval_locked.json}"
export CALIBQD_OUT_BENCH="${CALIBQD_OUT_BENCH:-outputs/benchmarks_heldout}"
export CALIBQD_OUT_ABL="${CALIBQD_OUT_ABL:-outputs/ablations_heldout}"
export CALIBQD_CACHE_DIR="${CALIBQD_CACHE_DIR:-outputs/dataset_cache}"
export CALIBQD_LOG_DIR="${CALIBQD_LOG_DIR:-logs/run}"
export CALIBQD_TASKS="${CALIBQD_TASKS:-walker2d hopper halfcheetah pen ant}"
export CALIBQD_SEEDS="${CALIBQD_SEEDS:-16 17 18 19 20 21 22 23 24 25}"
export CALIBQD_EVAL_EPISODES="${CALIBQD_EVAL_EPISODES:-10}"
export CALIBQD_SUITE="${CALIBQD_SUITE:-full}"
export CALIBQD_THREADS="${CALIBQD_THREADS:-4}"
export CALIBQD_SEED_WORKERS="${CALIBQD_SEED_WORKERS:-1}"
export CALIBQD_STRICT_LOCKED="${CALIBQD_STRICT_LOCKED:-0}"
export CALIBQD_EXTENDED="${CALIBQD_EXTENDED:-1}"
export CALIBQD_UNCERTAINTY_SOURCE="${CALIBQD_UNCERTAINTY_SOURCE:-auto}"
export CALIBQD_TMUX_SESSION="${CALIBQD_TMUX_SESSION:-calibqd}"

# Unbuffered Python stdout and compact glibc arena count (avoid forcing MUJOCO_GL on headless CPU servers)
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"

mkdir -p "${CALIBQD_OUT_BENCH}" "${CALIBQD_OUT_ABL}" "${CALIBQD_CACHE_DIR}" "${CALIBQD_LOG_DIR}"

activate_venv() {
    if [[ -f "${REPO_ROOT}/.venv/bin/activate" ]]; then
        # shellcheck disable=SC1091
        source "${REPO_ROOT}/.venv/bin/activate"
    else
        echo "[ERROR] .venv not found at ${REPO_ROOT}/.venv — run bash scripts/linux/setup_env.sh first." >&2
        exit 1
    fi
}

configure_threads() {
    local n="${1:-${CALIBQD_THREADS}}"
    export OMP_NUM_THREADS="${n}"
    export MKL_NUM_THREADS="${n}"
    export OPENBLAS_NUM_THREADS="${n}"
    export NUMEXPR_NUM_THREADS="${n}"
    export TORCH_NUM_THREADS="${n}"
    export TORCH_NUM_INTEROP_THREADS=1
    export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
    export KMP_BLOCKTIME="${KMP_BLOCKTIME:-0}"
}

warn_if_oversubscribed() {
    local workers="${1:-1}"
    local threads="${2:-${CALIBQD_THREADS}}"
    if command -v nproc >/dev/null 2>&1; then
        local cores
        cores="$(env -u OMP_NUM_THREADS nproc)"
        local requested=$(( workers * threads ))
        if (( requested > cores )); then
            log_ts "[WARN] Requested ${workers} workers x ${threads} threads = ${requested} > ${cores} CPU cores (possible oversubscription)."
        fi
    fi
}

log_ts() {
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*"
}

update_stage_status() {
    local stage="$1"
    local state="$2"
    local detail="${3:-}"
    local status_file="${CALIBQD_LOG_DIR}/stage_status.tsv"
    printf "%s\t%s\t%s\t%s\n" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${stage}" "${state}" "${detail}" >> "${status_file}"
}

verify_locked_config() {
    if [[ ! -f "${CALIBQD_CONFIG}" ]]; then
        echo "[ERROR] Locked config not found: ${CALIBQD_CONFIG}" >&2
        exit 1
    fi
    local sha
    sha="$(sha256sum "${CALIBQD_CONFIG}" | awk '{print $1}')"
    log_ts "Config: ${CALIBQD_CONFIG} (SHA-256: ${sha:0:12})"
    CALIBQD_STRICT_LOCKED="${CALIBQD_STRICT_LOCKED:-0}" CALIBQD_CONFIG="${CALIBQD_CONFIG}" python -c "
import os
from calibqd.config import CalibQDConfig
cfg = CalibQDConfig.from_json(os.environ['CALIBQD_CONFIG'])
strict = os.environ.get('CALIBQD_STRICT_LOCKED', '0') == '1'
if strict:
    assert cfg.agent.detector_mode == 'conformal_dyn'
    assert cfg.agent.adapter_type == 'coupled_ridge'
    assert cfg.agent.use_explicit_elite_bank is True
    assert cfg.agent.tier2_defer_mppi_on_reject is True
print(
    'Config verified OK:',
    f'detector={cfg.agent.detector_mode}',
    f'adapter={cfg.agent.adapter_type}',
    f'explicit_bank={cfg.agent.use_explicit_elite_bank}',
    f'defer_mppi={cfg.agent.tier2_defer_mppi_on_reject}',
    f'(strict={strict})',
)
"
}
