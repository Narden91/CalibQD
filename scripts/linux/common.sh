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
    export MKL_DYNAMIC=FALSE
    export OPENBLAS_NUM_THREADS="${n}"
    export NUMEXPR_NUM_THREADS="${n}"
    export VECLIB_MAXIMUM_THREADS="${n}"
    export TORCH_NUM_THREADS="${n}"
    export TORCH_NUM_INTEROP_THREADS=1
    export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
    export KMP_BLOCKTIME="${KMP_BLOCKTIME:-0}"
}

detect_cpu_cores() {
    if command -v nproc >/dev/null 2>&1; then
        env -u OMP_NUM_THREADS nproc
    else
        echo "8"
    fi
}

# Resolve CALIBQD_SEED_WORKERS and CALIBQD_THREADS when set to "auto" (or empty) from live nproc.
# Maximizes multi-core CPU throughput across parallel tasks x seeds x intra-op threads (capped at 8 for K=8 bmm)
# with zero core oversubscription.
auto_size_multithread() {
    local num_tasks="${1:-1}"
    local num_seeds="${2:-1}"
    local mode="${3:-parallel}"
    local cores
    cores="$(detect_cpu_cores)"
    local task_workers=1
    if [[ "${mode}" == "parallel" && "${num_tasks}" -gt 1 ]]; then
        task_workers="${num_tasks}"
    fi

    if [[ -z "${CALIBQD_SEED_WORKERS:-}" || "${CALIBQD_SEED_WORKERS}" == "auto" ]]; then
        if (( num_seeds <= 1 )); then
            CALIBQD_SEED_WORKERS=1
        elif (( cores >= task_workers * num_seeds * 2 )); then
            CALIBQD_SEED_WORKERS="${num_seeds}"
        elif (( cores >= task_workers * 2 )); then
            CALIBQD_SEED_WORKERS=$(( cores / (task_workers * 2) ))
            if (( CALIBQD_SEED_WORKERS < 1 )); then
                CALIBQD_SEED_WORKERS=1
            elif (( CALIBQD_SEED_WORKERS > num_seeds )); then
                CALIBQD_SEED_WORKERS="${num_seeds}"
            fi
        else
            CALIBQD_SEED_WORKERS=1
        fi
    fi
    export CALIBQD_SEED_WORKERS

    if [[ -z "${CALIBQD_THREADS:-}" || "${CALIBQD_THREADS}" == "auto" ]]; then
        local total_workers=$(( task_workers * CALIBQD_SEED_WORKERS ))
        if (( total_workers < 1 )); then
            total_workers=1
        fi
        local auto_threads=$(( cores / total_workers ))
        if (( auto_threads < 1 )); then
            auto_threads=1
        elif (( auto_threads > 8 )); then
            auto_threads=8
        fi
        CALIBQD_THREADS="${auto_threads}"
    fi
    export CALIBQD_THREADS
    log_ts "[multithread] cores=${cores} mode=${mode} task_workers=${task_workers} seed_workers=${CALIBQD_SEED_WORKERS} threads=${CALIBQD_THREADS} (total=$(( task_workers * CALIBQD_SEED_WORKERS * CALIBQD_THREADS ))/${cores})"
}

apply_stage1_defaults() {
    export CALIBQD_CONFIG="configs/neurips2027_stage1.json"
    export CALIBQD_OUT_BENCH="outputs/neurips2027_stage1"
    export CALIBQD_OUT_ABL="outputs/neurips2027_stage1_ablations"
    export CALIBQD_LOG_DIR="logs/stage1"
    export CALIBQD_TASKS="walker2d halfcheetah ant"
    export CALIBQD_SEEDS="0 1 2"
    export CALIBQD_CAUSAL_SEEDS="0 1 2"
    export CALIBQD_CAL_SEEDS="0 1 2"
    export CALIBQD_EVAL_EPISODES="5"
    export CALIBQD_CAUSAL_EPISODES="5"
    export CALIBQD_SUITE="dual"
    export CALIBQD_UNCERTAINTY_SOURCE="auto"
    export CALIBQD_EXTENDED=0
    export CALIBQD_STRICT_LOCKED=0
    export CALIBQD_TMUX_SESSION="calibqd-stage1"
    mkdir -p "${CALIBQD_OUT_BENCH}" "${CALIBQD_OUT_ABL}" "${CALIBQD_CACHE_DIR}" "${CALIBQD_LOG_DIR}"
}

apply_stage2_defaults() {
    if [[ -f "configs/neurips2027_stage2_locked.json" ]]; then
        export CALIBQD_CONFIG="configs/neurips2027_stage2_locked.json"
    else
        export CALIBQD_CONFIG="configs/neurips2027_stage1.json"
    fi
    export CALIBQD_OUT_BENCH="outputs/neurips2027_stage2"
    export CALIBQD_OUT_ABL="outputs/neurips2027_stage2_ablations"
    export CALIBQD_LOG_DIR="logs/stage2"
    export CALIBQD_TASKS="walker2d hopper halfcheetah pen ant"
    export CALIBQD_SEEDS="26 27 28 29 30 31 32 33 34 35"
    export CALIBQD_CAUSAL_SEEDS="26 27 28 29 30"
    export CALIBQD_CAL_SEEDS="26 27 28 29 30 31 32 33 34 35"
    export CALIBQD_EVAL_EPISODES="10"
    export CALIBQD_CAUSAL_EPISODES="5"
    export CALIBQD_SUITE="dual"
    export CALIBQD_UNCERTAINTY_SOURCE="auto"
    export CALIBQD_EXTENDED=0
    export CALIBQD_STRICT_LOCKED=0
    export CALIBQD_TMUX_SESSION="calibqd-stage2"
    mkdir -p "${CALIBQD_OUT_BENCH}" "${CALIBQD_OUT_ABL}" "${CALIBQD_CACHE_DIR}" "${CALIBQD_LOG_DIR}"
}

launch_in_tmux() {
    local session="$1"
    shift
    if ! command -v tmux >/dev/null 2>&1; then
        echo "[ERROR] tmux not installed. Install tmux or omit --tmux (or wrap in nohup)." >&2
        exit 1
    fi
    if tmux has-session -t "${session}" 2>/dev/null; then
        echo "[INFO] tmux session '${session}' already exists."
        echo "  Attach: tmux attach -t ${session}"
        return 0
    fi
    mkdir -p "${CALIBQD_LOG_DIR}"
    local launch_script="${CALIBQD_LOG_DIR}/tmux_${session}.sh"
    {
        echo "#!/usr/bin/env bash"
        echo "set -euo pipefail"
        printf 'cd %q\n' "${REPO_ROOT}"
        local var_name
        for var_name in \
            CALIBQD_CONFIG \
            CALIBQD_OUT_BENCH \
            CALIBQD_OUT_ABL \
            CALIBQD_CACHE_DIR \
            CALIBQD_LOG_DIR \
            CALIBQD_TASKS \
            CALIBQD_SEEDS \
            CALIBQD_EVAL_EPISODES \
            CALIBQD_SUITE \
            CALIBQD_THREADS \
            CALIBQD_SEED_WORKERS \
            CALIBQD_STRICT_LOCKED \
            CALIBQD_EXTENDED \
            CALIBQD_UNCERTAINTY_SOURCE \
            CALIBQD_CAUSAL_SEEDS \
            CALIBQD_CAL_SEEDS \
            CALIBQD_CAUSAL_EPISODES \
            CALIBQD_TMUX_SESSION \
            MUJOCO_GL; do
            if [[ -n "${!var_name+x}" ]]; then
                printf 'export %s=%q\n' "${var_name}" "${!var_name}"
            fi
        done
        local arg
        printf '%q' "$1"
        shift
        for arg in "$@"; do
            printf ' %q' "${arg}"
        done
        printf ' 2>&1 | tee -a %q\n' "${CALIBQD_LOG_DIR}/master.log"
    } > "${launch_script}"
    chmod +x "${launch_script}"
    tmux new-session -d -s "${session}" "bash '${launch_script}'"
    echo "Started detached tmux session '${session}'."
    echo "  Attach  : tmux attach -t ${session}"
    echo "  Logs    : tail -f ${CALIBQD_LOG_DIR}/master.log"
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
