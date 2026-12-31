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
SKIP_ABLATIONS=0
SKIP_LATENCY=0
SKIP_SYNC=0
STAGE_PRESET=""
ALL_FIVE=0
MODE="sequential"
SETUP_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage1) STAGE_PRESET="stage1"; apply_stage1_defaults; CALIBQD_THREADS="auto"; CALIBQD_SEED_WORKERS="auto"; SKIP_SYNC=1; shift ;;
        --stage2) STAGE_PRESET="stage2"; apply_stage2_defaults; CALIBQD_THREADS="auto"; CALIBQD_SEED_WORKERS="auto"; shift ;;
        --all-5-tasks) ALL_FIVE=1; shift ;;
        --tmux) USE_TMUX=1; shift ;;
        --skip-setup) SKIP_SETUP=1; shift ;;
        --skip-ablations) SKIP_ABLATIONS=1; shift ;;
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
            echo "Usage: $0 [--stage1|--stage2] [--all-5-tasks] [--tmux] [--parallel|--sequential] [--threads auto|4] [--seed-workers auto|1] [--cpu|--cuda cu124] [--skip-setup] [--skip-ablations] [--skip-latency] [--skip-sync] [--tasks '...'] [--seeds '...'] [--uncertainty-source auto]"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ "${ALL_FIVE}" -eq 1 ]]; then
    export CALIBQD_TASKS="walker2d hopper halfcheetah pen ant"
fi

# shellcheck disable=SC2206
_TASKS_ARR=(${CALIBQD_TASKS})
# shellcheck disable=SC2206
_SEEDS_ARR=(${CALIBQD_SEEDS})
if [[ "${CALIBQD_THREADS}" == "auto" || "${CALIBQD_SEED_WORKERS}" == "auto" ]]; then
    auto_size_multithread "${#_TASKS_ARR[@]}" "${#_SEEDS_ARR[@]}" "${MODE}"
fi

if [[ "${USE_TMUX}" -eq 1 ]]; then
    FORWARD_ARGS=(--"${MODE}" --threads "${CALIBQD_THREADS}" --seed-workers "${CALIBQD_SEED_WORKERS}" --uncertainty-source "${CALIBQD_UNCERTAINTY_SOURCE}")
    if [[ "${SKIP_SETUP}" -eq 1 ]]; then FORWARD_ARGS+=(--skip-setup); fi
    if [[ "${SKIP_ABLATIONS}" -eq 1 ]]; then FORWARD_ARGS+=(--skip-ablations); fi
    if [[ "${SKIP_LATENCY}" -eq 1 ]]; then FORWARD_ARGS+=(--skip-latency); fi
    if [[ "${SKIP_SYNC}" -eq 1 ]]; then FORWARD_ARGS+=(--skip-sync); fi
    if [[ ${#SETUP_ARGS[@]} -gt 0 ]]; then FORWARD_ARGS+=("${SETUP_ARGS[@]}"); fi
    launch_in_tmux "${CALIBQD_TMUX_SESSION}" bash scripts/linux/run_all.sh "${FORWARD_ARGS[@]}"
    if [[ -n "${STAGE_PRESET}" ]]; then
        echo "  Monitor : bash scripts/linux/launch_status.sh --${STAGE_PRESET}"
    else
        echo "  Monitor : bash scripts/linux/launch_status.sh"
    fi
    exit 0
fi

if [[ "${SKIP_SETUP}" -eq 0 ]]; then
    bash "${SCRIPT_DIR}/setup_env.sh" ${SETUP_ARGS[@]+"${SETUP_ARGS[@]}"} --prefetch-datasets
fi

activate_venv
verify_locked_config
log_ts "=== CalibQD Master Run Starting (preset=${STAGE_PRESET:-default}, mode=${MODE}, threads=${CALIBQD_THREADS}, seed_workers=${CALIBQD_SEED_WORKERS}, src=${CALIBQD_UNCERTAINTY_SOURCE}) ==="
log_ts "Tasks: ${CALIBQD_TASKS}"
log_ts "Seeds: ${CALIBQD_SEEDS}"
log_ts "Bench output: ${CALIBQD_OUT_BENCH}"
log_ts "Ablation output: ${CALIBQD_OUT_ABL}"

bash "${SCRIPT_DIR}/launch_benchmark.sh" "--${MODE}" --threads "${CALIBQD_THREADS}" --seed-workers "${CALIBQD_SEED_WORKERS}"
if [[ "${SKIP_ABLATIONS}" -eq 0 ]]; then
    bash "${SCRIPT_DIR}/launch_ablations.sh" "--${MODE}" --threads "${CALIBQD_THREADS}" --seed-workers "${CALIBQD_SEED_WORKERS}"
fi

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
