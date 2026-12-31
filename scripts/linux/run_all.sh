#!/usr/bin/env bash
# Master end-to-end launcher for CalibQD Linux held-out confirmation.
# Usage:
#   bash scripts/linux/run_all.sh --tmux --parallel --threads 4 --cpu
#   bash scripts/linux/run_all.sh --tmux --sequential --cuda cu124 --skip-setup
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

USE_TMUX=0
SKIP_SETUP=0
SKIP_LATENCY=0
SKIP_SYNC=0
MODE="sequential"
SETUP_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tmux) USE_TMUX=1; shift ;;
        --skip-setup) SKIP_SETUP=1; shift ;;
        --skip-latency) SKIP_LATENCY=1; shift ;;
        --skip-sync) SKIP_SYNC=1; shift ;;
        --parallel) MODE="parallel"; shift ;;
        --sequential) MODE="sequential"; shift ;;
        --cpu) SETUP_ARGS+=(--cpu); shift ;;
        --cuda) SETUP_ARGS+=(--cuda "${2:-cu124}"); shift 2 ;;
        --threads) CALIBQD_THREADS="$2"; shift 2 ;;
        --seed-workers) CALIBQD_SEED_WORKERS="$2"; shift 2 ;;
        --tasks) CALIBQD_TASKS="$2"; shift 2 ;;
        --seeds) CALIBQD_SEEDS="$2"; shift 2 ;;
        --uncertainty-source) CALIBQD_UNCERTAINTY_SOURCE="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--tmux] [--parallel|--sequential] [--threads 4] [--seed-workers 1] [--cpu|--cuda cu124] [--skip-setup] [--skip-latency] [--skip-sync] [--tasks '...'] [--seeds '...'] [--uncertainty-source auto]"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ "${USE_TMUX}" -eq 1 ]]; then
    if ! command -v tmux >/dev/null 2>&1; then
        echo "[ERROR] tmux not installed. Install tmux or omit --tmux (or wrap in nohup)." >&2
        exit 1
    fi
    if tmux has-session -t "${CALIBQD_TMUX_SESSION}" 2>/dev/null; then
        echo "[INFO] tmux session '${CALIBQD_TMUX_SESSION}' already exists."
        echo "  Attach: tmux attach -t ${CALIBQD_TMUX_SESSION}"
        echo "  Status: bash scripts/linux/launch_status.sh"
        exit 0
    fi
    FORWARD_ARGS=(--"${MODE}" --threads "${CALIBQD_THREADS}" --seed-workers "${CALIBQD_SEED_WORKERS}" --uncertainty-source "${CALIBQD_UNCERTAINTY_SOURCE}")
    if [[ "${SKIP_SETUP}" -eq 1 ]]; then FORWARD_ARGS+=(--skip-setup); fi
    if [[ "${SKIP_LATENCY}" -eq 1 ]]; then FORWARD_ARGS+=(--skip-latency); fi
    if [[ "${SKIP_SYNC}" -eq 1 ]]; then FORWARD_ARGS+=(--skip-sync); fi
    if [[ ${#SETUP_ARGS[@]} -gt 0 ]]; then FORWARD_ARGS+=("${SETUP_ARGS[@]}"); fi

    LAUNCH_SCRIPT="${CALIBQD_LOG_DIR}/tmux_launch.sh"
    {
        echo "#!/usr/bin/env bash"
        echo "set -euo pipefail"
        printf 'cd %q\n' "${REPO_ROOT}"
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
            MUJOCO_GL; do
            if [[ -n "${!var_name+x}" ]]; then
                printf 'export %s=%q\n' "${var_name}" "${!var_name}"
            fi
        done
        printf 'bash scripts/linux/run_all.sh'
        for arg in "${FORWARD_ARGS[@]}"; do
            printf ' %q' "${arg}"
        done
        printf ' 2>&1 | tee -a %q\n' "${CALIBQD_LOG_DIR}/master.log"
    } > "${LAUNCH_SCRIPT}"
    chmod +x "${LAUNCH_SCRIPT}"
    tmux new-session -d -s "${CALIBQD_TMUX_SESSION}" "bash '${LAUNCH_SCRIPT}'"
    echo "Started detached tmux session '${CALIBQD_TMUX_SESSION}'."
    echo "  Monitor : bash scripts/linux/launch_status.sh"
    echo "  Attach  : tmux attach -t ${CALIBQD_TMUX_SESSION}"
    echo "  Logs    : tail -f ${CALIBQD_LOG_DIR}/master.log"
    exit 0
fi

if [[ "${SKIP_SETUP}" -eq 0 ]]; then
    bash "${SCRIPT_DIR}/setup_env.sh" ${SETUP_ARGS[@]+"${SETUP_ARGS[@]}"} --prefetch-datasets
fi

activate_venv
verify_locked_config
log_ts "=== CalibQD Master Run Starting (mode=${MODE}, threads=${CALIBQD_THREADS}, seed_workers=${CALIBQD_SEED_WORKERS}, src=${CALIBQD_UNCERTAINTY_SOURCE}) ==="
log_ts "Tasks: ${CALIBQD_TASKS}"
log_ts "Seeds: ${CALIBQD_SEEDS}"
log_ts "Bench output: ${CALIBQD_OUT_BENCH}"
log_ts "Ablation output: ${CALIBQD_OUT_ABL}"

bash "${SCRIPT_DIR}/launch_benchmark.sh" "--${MODE}" --threads "${CALIBQD_THREADS}" --seed-workers "${CALIBQD_SEED_WORKERS}"
bash "${SCRIPT_DIR}/launch_ablations.sh" "--${MODE}" --threads "${CALIBQD_THREADS}" --seed-workers "${CALIBQD_SEED_WORKERS}"

if [[ "${SKIP_LATENCY}" -eq 0 ]]; then
    LAT_FLAGS=()
    if [[ " ${SETUP_ARGS[*]:-} " == *" --cpu "* ]]; then
        LAT_FLAGS=(--skip-gpu)
    fi
    bash "${SCRIPT_DIR}/launch_latency.sh" ${LAT_FLAGS[@]+"${LAT_FLAGS[@]}"}
fi

if [[ "${SKIP_SYNC}" -eq 0 ]]; then
    bash "${SCRIPT_DIR}/sync_and_report.sh"
fi

update_stage_status "all" "done" "completed all stages"
log_ts "=== CalibQD Master Run Complete ==="
