#!/usr/bin/env bash
# Launch CalibQD multi-seed held-out evaluation (fresh seeds 16..25, disjoint ep_seeds).
# Supports sequential (GPU / low-core) and parallel (multi-core CPU server) modes with full --resume.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

MODE="sequential"
SMOKE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --parallel) MODE="parallel"; shift ;;
        --sequential) MODE="sequential"; shift ;;
        --no-extended) CALIBQD_EXTENDED=0; shift ;;
        --smoke) SMOKE=1; shift ;;
        --tasks) CALIBQD_TASKS="$2"; shift 2 ;;
        --seeds) CALIBQD_SEEDS="$2"; shift 2 ;;
        --eval-episodes) CALIBQD_EVAL_EPISODES="$2"; shift 2 ;;
        --suite) CALIBQD_SUITE="$2"; shift 2 ;;
        --uncertainty-source) CALIBQD_UNCERTAINTY_SOURCE="$2"; shift 2 ;;
        --threads) CALIBQD_THREADS="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--parallel|--sequential] [--no-extended] [--smoke] [--tasks 'walker2d ...'] [--seeds '16 17 ...'] [--suite full] [--uncertainty-source auto] [--threads 4]"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

activate_venv
configure_threads "${CALIBQD_THREADS}"
verify_locked_config

EXT_FLAG=()
if [[ "${CALIBQD_EXTENDED}" -eq 1 ]]; then
    EXT_FLAG=(--include-extended-baselines)
fi

if [[ "${SMOKE}" -eq 1 ]]; then
    log_ts "=== Running 1-seed smoke test (walker2d, seed 99, 2 episodes, moderate suite) ==="
    python -u scripts/run_benchmark.py \
        --config "${CALIBQD_CONFIG}" \
        --task walker2d \
        --seeds 99 \
        --uncertainty-source "${CALIBQD_UNCERTAINTY_SOURCE}" \
        --perturbation-suite moderate \
        --eval-episodes 2 \
        --max-eval-steps 200 \
        --max-episodes 250 \
        --dataset-cache-dir "${CALIBQD_CACHE_DIR}" \
        --output-dir outputs/smoke_check \
        ${EXT_FLAG[@]+"${EXT_FLAG[@]}"} 2>&1 | tee "${CALIBQD_LOG_DIR}/smoke.log"
    log_ts "=== Smoke check passed ==="
    exit 0
fi

# shellcheck disable=SC2206
TASKS=(${CALIBQD_TASKS})
# shellcheck disable=SC2206
SEEDS=(${CALIBQD_SEEDS})

run_task() {
    local task="$1"
    local max_steps=1000
    if [[ "${task}" == "pen" ]]; then
        max_steps=200
    fi
    local log_file="${CALIBQD_LOG_DIR}/bench_${task}.log"
    update_stage_status "bench:${task}" "running" "seeds=${CALIBQD_SEEDS}"
    log_ts "[bench:${task}] starting (seeds=${CALIBQD_SEEDS}, suite=${CALIBQD_SUITE}, eps=${CALIBQD_EVAL_EPISODES}, max_steps=${max_steps}, src=${CALIBQD_UNCERTAINTY_SOURCE}, threads=${CALIBQD_THREADS})"
    if python -u scripts/run_benchmark.py \
        --config "${CALIBQD_CONFIG}" \
        --task "${task}" \
        --seeds "${SEEDS[@]}" \
        --uncertainty-source "${CALIBQD_UNCERTAINTY_SOURCE}" \
        --perturbation-suite "${CALIBQD_SUITE}" \
        --eval-episodes "${CALIBQD_EVAL_EPISODES}" \
        --max-eval-steps "${max_steps}" \
        --dataset-cache-dir "${CALIBQD_CACHE_DIR}" \
        --output-dir "${CALIBQD_OUT_BENCH}" \
        --resume \
        ${EXT_FLAG[@]+"${EXT_FLAG[@]}"} > "${log_file}" 2>&1; then
        update_stage_status "bench:${task}" "done" "${CALIBQD_OUT_BENCH}/${task}/results.json"
        log_ts "[bench:${task}] DONE"
    else
        update_stage_status "bench:${task}" "failed" "see ${log_file}"
        log_ts "[bench:${task}] FAILED (see ${log_file})"
        return 1
    fi
}

log_ts "=== CalibQD Benchmark Launch (mode=${MODE}, tasks=${#TASKS[@]}, seeds=${#SEEDS[@]}, src=${CALIBQD_UNCERTAINTY_SOURCE}, threads=${CALIBQD_THREADS}) ==="

if [[ "${MODE}" == "parallel" ]]; then
    PIDS=()
    FAILED=0
    for t in "${TASKS[@]}"; do
        run_task "${t}" &
        PIDS+=("$!")
    done
    for i in "${!PIDS[@]}"; do
        if ! wait "${PIDS[$i]}"; then
            FAILED=1
        fi
    done
    if [[ "${FAILED}" -ne 0 ]]; then
        log_ts "[ERROR] One or more benchmark tasks failed. Inspect ${CALIBQD_LOG_DIR}/bench_*.log"
        exit 1
    fi
else
    for t in "${TASKS[@]}"; do
        run_task "${t}"
    done
fi

log_ts "=== All benchmark tasks completed cleanly ==="
