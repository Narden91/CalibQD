#!/usr/bin/env bash
# Launch CalibQD multi-seed held-out evaluation (fresh seeds 16..25, disjoint ep_seeds).
# Supports sequential (GPU / low-core) and parallel (multi-core CPU server) modes with full --resume.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

MODE="sequential"
SMOKE=0
SEED_WORKERS="${CALIBQD_SEED_WORKERS:-1}"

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
        --seed-workers) SEED_WORKERS="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--parallel|--sequential] [--no-extended] [--smoke] [--tasks 'walker2d ...'] [--seeds '16 17 ...'] [--suite full|dual] [--uncertainty-source auto] [--threads auto|4] [--seed-workers auto|1]"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

# shellcheck disable=SC2206
TASKS=(${CALIBQD_TASKS})
# shellcheck disable=SC2206
SEEDS=(${CALIBQD_SEEDS})

export CALIBQD_SEED_WORKERS="${SEED_WORKERS}"
if [[ "${CALIBQD_THREADS}" == "auto" || "${CALIBQD_SEED_WORKERS}" == "auto" ]]; then
    auto_size_multithread "${#TASKS[@]}" "${#SEEDS[@]}" "${MODE}"
    SEED_WORKERS="${CALIBQD_SEED_WORKERS}"
fi

if ! [[ "${SEED_WORKERS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] --seed-workers must be a positive integer or 'auto'; got '${SEED_WORKERS}'." >&2
    exit 2
fi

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

TASK_WORKERS=1
if [[ "${MODE}" == "parallel" ]]; then
    TASK_WORKERS="${#TASKS[@]}"
fi
warn_if_oversubscribed "$(( TASK_WORKERS * SEED_WORKERS ))" "${CALIBQD_THREADS}"

run_task() {
    local task="$1"
    local max_steps=1000
    if [[ "${task}" == "pen" ]]; then
        max_steps=200
    fi
    local log_file="${CALIBQD_LOG_DIR}/bench_${task}.log"
    update_stage_status "bench:${task}" "running" "seeds=${CALIBQD_SEEDS} seed_workers=${SEED_WORKERS}"
    log_ts "[bench:${task}] starting (seeds=${CALIBQD_SEEDS}, suite=${CALIBQD_SUITE}, eps=${CALIBQD_EVAL_EPISODES}, max_steps=${max_steps}, src=${CALIBQD_UNCERTAINTY_SOURCE}, threads=${CALIBQD_THREADS}, seed_workers=${SEED_WORKERS})"

    if (( SEED_WORKERS > 1 && ${#SEEDS[@]} > 1 )); then
        local active_pids=()
        local failed=0
        local s
        for s in "${SEEDS[@]}"; do
            local seed_log="${CALIBQD_LOG_DIR}/bench_${task}_s${s}.log"
            python -u scripts/run_benchmark.py \
                --config "${CALIBQD_CONFIG}" \
                --task "${task}" \
                --seeds "${s}" \
                --uncertainty-source "${CALIBQD_UNCERTAINTY_SOURCE}" \
                --perturbation-suite "${CALIBQD_SUITE}" \
                --eval-episodes "${CALIBQD_EVAL_EPISODES}" \
                --max-eval-steps "${max_steps}" \
                --dataset-cache-dir "${CALIBQD_CACHE_DIR}" \
                --output-dir "${CALIBQD_OUT_BENCH}" \
                --resume \
                ${EXT_FLAG[@]+"${EXT_FLAG[@]}"} > "${seed_log}" 2>&1 &
            active_pids+=("$!")
            if (( ${#active_pids[@]} >= SEED_WORKERS )); then
                if ! wait "${active_pids[0]}"; then
                    failed=1
                fi
                active_pids=("${active_pids[@]:1}")
            fi
        done
        local pid
        for pid in "${active_pids[@]}"; do
            if ! wait "${pid}"; then
                failed=1
            fi
        done
        if [[ "${failed}" -ne 0 ]]; then
            update_stage_status "bench:${task}" "failed" "see ${CALIBQD_LOG_DIR}/bench_${task}_s*.log"
            log_ts "[bench:${task}] FAILED in seed worker pool (see ${CALIBQD_LOG_DIR}/bench_${task}_s*.log)"
            return 1
        fi
    fi

    # Single-process run (SEED_WORKERS==1) or fast cached aggregation pass into results.json (SEED_WORKERS>1).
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

log_ts "=== CalibQD Benchmark Launch (mode=${MODE}, tasks=${#TASKS[@]}, seeds=${#SEEDS[@]}, src=${CALIBQD_UNCERTAINTY_SOURCE}, threads=${CALIBQD_THREADS}, seed_workers=${SEED_WORKERS}) ==="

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
