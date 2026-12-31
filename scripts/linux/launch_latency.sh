#!/usr/bin/env bash
# Profile warmed GPU (CUDA Graphs) + CPU (1t / 4t) end-to-end controller latency
# loading locked stage checkpoints from CALIBQD_OUT_BENCH (zero toy proxy fallback).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

TASK="walker2d"
SEED=""
SKIP_GPU=0
STEPS=300
WARMUP=120

while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage1) apply_stage1_defaults; shift ;;
        --stage2) apply_stage2_defaults; shift ;;
        --task) TASK="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --skip-gpu) SKIP_GPU=1; shift ;;
        --steps) STEPS="$2"; shift 2 ;;
        --warmup-steps) WARMUP="$2"; shift 2 ;;
        --uncertainty-source) CALIBQD_UNCERTAINTY_SOURCE="$2"; shift 2 ;;
        --threads) CALIBQD_THREADS="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--stage1|--stage2] [--task walker2d] [--seed 0] [--skip-gpu] [--steps 300] [--warmup-steps 120] [--uncertainty-source auto] [--threads auto|4]"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ "${CALIBQD_THREADS}" == "auto" ]]; then
    auto_size_multithread 1 1 "sequential"
fi

activate_venv
configure_threads "${CALIBQD_THREADS}"
verify_locked_config

if [[ -z "${SEED}" ]]; then
    # Default to first seed in CALIBQD_SEEDS
    # shellcheck disable=SC2206
    SEEDS_ARR=(${CALIBQD_SEEDS})
    SEED="${SEEDS_ARR[0]}"
fi

GPU_FLAG=()
if [[ "${SKIP_GPU}" -eq 1 ]]; then
    GPU_FLAG=(--skip-gpu)
elif ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    log_ts "[latency] No CUDA GPU detected; adding --skip-gpu automatically."
    GPU_FLAG=(--skip-gpu)
fi

log_file="${CALIBQD_LOG_DIR}/latency_${TASK}_s${SEED}.log"
update_stage_status "latency" "running" "task=${TASK} seed=${SEED}"
log_ts "[latency] profiling ${TASK} seed=${SEED} (warmup=${WARMUP}, steps=${STEPS}, src=${CALIBQD_UNCERTAINTY_SOURCE})"

python -u scripts/profile_latency.py \
    --config "${CALIBQD_CONFIG}" \
    --task "${TASK}" \
    --seed "${SEED}" \
    --uncertainty-source "${CALIBQD_UNCERTAINTY_SOURCE}" \
    --checkpoint-root "${CALIBQD_OUT_BENCH}" \
    --dataset-cache-dir "${CALIBQD_CACHE_DIR}" \
    --warmup-steps "${WARMUP}" \
    --steps "${STEPS}" \
    --cpu-threads 1 4 \
    --output "${CALIBQD_OUT_ABL}/latency_profile.json" \
    ${GPU_FLAG[@]+"${GPU_FLAG[@]}"} > "${log_file}" 2>&1

update_stage_status "latency" "done" "${CALIBQD_OUT_ABL}/latency_profile.json"
log_ts "[latency] DONE -> ${CALIBQD_OUT_ABL}/latency_profile.json"
