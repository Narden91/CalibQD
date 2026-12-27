#!/usr/bin/env bash
# Launch leak-free calibration + single-factor causal ablations (4-way detector,
# 3-way adapter, explicit-elite bank vs distilled actor, Pillar-1 QD calibration, TD3+BC, eta).
# Reuses locked stage checkpoints from CALIBQD_OUT_BENCH with zero retraining drift.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

MODE="sequential"
CAUSAL_SEEDS="${CALIBQD_CAUSAL_SEEDS:-16 17 18 19 20}"
CAL_SEEDS="${CALIBQD_CAL_SEEDS:-${CALIBQD_SEEDS}}"
CAUSAL_EPISODES="${CALIBQD_CAUSAL_EPISODES:-5}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --parallel) MODE="parallel"; shift ;;
        --sequential) MODE="sequential"; shift ;;
        --tasks) CALIBQD_TASKS="$2"; shift 2 ;;
        --cal-seeds) CAL_SEEDS="$2"; shift 2 ;;
        --causal-seeds) CAUSAL_SEEDS="$2"; shift 2 ;;
        --eval-episodes) CAUSAL_EPISODES="$2"; shift 2 ;;
        --uncertainty-source) CALIBQD_UNCERTAINTY_SOURCE="$2"; shift 2 ;;
        --threads) CALIBQD_THREADS="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--parallel|--sequential] [--tasks '...'] [--cal-seeds '16..25'] [--causal-seeds '16..20'] [--eval-episodes 5] [--uncertainty-source auto] [--threads 4]"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

activate_venv
configure_threads "${CALIBQD_THREADS}"
verify_locked_config

# shellcheck disable=SC2206
TASKS=(${CALIBQD_TASKS})
# shellcheck disable=SC2206
CAL_S=(${CAL_SEEDS})
# shellcheck disable=SC2206
CAU_S=(${CAUSAL_SEEDS})

run_calibration_stage() {
    local log_file="${CALIBQD_LOG_DIR}/ablation_calibration.log"
    update_stage_status "abl:calibration" "running" "seeds=${CAL_SEEDS}"
    log_ts "[abl:calibration] starting leak-free calibration across ${TASKS[*]}"
    if python -u scripts/run_causal_ablations.py \
        --config "${CALIBQD_CONFIG}" \
        --tasks "${TASKS[@]}" \
        --seeds "${CAL_S[@]}" \
        --uncertainty-source "${CALIBQD_UNCERTAINTY_SOURCE}" \
        --checkpoint-root "${CALIBQD_OUT_BENCH}" \
        --dataset-cache-dir "${CALIBQD_CACHE_DIR}" \
        --output-dir "${CALIBQD_OUT_ABL}" \
        --skip-causal > "${log_file}" 2>&1; then
        update_stage_status "abl:calibration" "done" "${CALIBQD_OUT_ABL}/calibration_4tasks_leakfree.json"
        log_ts "[abl:calibration] DONE"
    else
        update_stage_status "abl:calibration" "failed" "see ${log_file}"
        log_ts "[abl:calibration] FAILED (see ${log_file})"
        return 1
    fi
}

run_causal_task() {
    local task="$1"
    local sub_out="${CALIBQD_OUT_ABL}/by_task/${task}"
    local log_file="${CALIBQD_LOG_DIR}/ablation_causal_${task}.log"
    mkdir -p "${sub_out}"
    update_stage_status "abl:causal:${task}" "running" "seeds=${CAUSAL_SEEDS}"
    log_ts "[abl:causal:${task}] starting (seeds=${CAUSAL_SEEDS}, eps=${CAUSAL_EPISODES}, src=${CALIBQD_UNCERTAINTY_SOURCE})"
    if python -u scripts/run_causal_ablations.py \
        --config "${CALIBQD_CONFIG}" \
        --tasks "${task}" \
        --seeds "${CAU_S[@]}" \
        --eval-episodes "${CAUSAL_EPISODES}" \
        --perturbation-suite "${CALIBQD_SUITE}" \
        --uncertainty-source "${CALIBQD_UNCERTAINTY_SOURCE}" \
        --checkpoint-root "${CALIBQD_OUT_BENCH}" \
        --dataset-cache-dir "${CALIBQD_CACHE_DIR}" \
        --output-dir "${sub_out}" \
        --skip-calibration > "${log_file}" 2>&1; then
        update_stage_status "abl:causal:${task}" "done" "${sub_out}"
        log_ts "[abl:causal:${task}] DONE"
    else
        update_stage_status "abl:causal:${task}" "failed" "see ${log_file}"
        log_ts "[abl:causal:${task}] FAILED (see ${log_file})"
        return 1
    fi
}

merge_causal_outputs() {
    log_ts "[abl:merge] merging per-task causal ablation JSONs into ${CALIBQD_OUT_ABL}"
    python -c "
import json
from pathlib import Path

out_dir = Path('${CALIBQD_OUT_ABL}')
by_task = out_dir / 'by_task'
tasks = '${CALIBQD_TASKS}'.split()
filenames = [
    'detector_3way.json',
    'mpr_distillation.json',
    'online_adapter_cmp.json',
    'eta_with_refs.json',
    'td3bc_plugin.json',
    'qd_calibration_ablation.json',
]
for fn in filenames:
    merged = None
    for t in tasks:
        p = by_task / t / fn
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding='utf-8'))
        if merged is None:
            merged = dict(data)
            merged['tasks'] = {}
        merged['tasks'].update(data.get('tasks', {}))
    if merged is not None:
        (out_dir / fn).write_text(json.dumps(merged, indent=2) + '\n', encoding='utf-8')
        print('Merged', fn, '->', sorted(merged['tasks'].keys()))
"
}

run_calibration_stage

if [[ "${MODE}" == "parallel" ]]; then
    PIDS=()
    FAILED=0
    for t in "${TASKS[@]}"; do
        run_causal_task "${t}" &
        PIDS+=("$!")
    done
    for i in "${!PIDS[@]}"; do
        if ! wait "${PIDS[$i]}"; then
            FAILED=1
        fi
    done
    if [[ "${FAILED}" -ne 0 ]]; then
        log_ts "[ERROR] One or more causal ablation tasks failed."
        exit 1
    fi
    merge_causal_outputs
else
    log_file="${CALIBQD_LOG_DIR}/ablation_causal_all.log"
    update_stage_status "abl:causal:all" "running" "seeds=${CAUSAL_SEEDS}"
    log_ts "[abl:causal:all] starting sequential causal ablations (${TASKS[*]})"
    python -u scripts/run_causal_ablations.py \
        --config "${CALIBQD_CONFIG}" \
        --tasks "${TASKS[@]}" \
        --seeds "${CAU_S[@]}" \
        --eval-episodes "${CAUSAL_EPISODES}" \
        --perturbation-suite "${CALIBQD_SUITE}" \
        --uncertainty-source "${CALIBQD_UNCERTAINTY_SOURCE}" \
        --checkpoint-root "${CALIBQD_OUT_BENCH}" \
        --dataset-cache-dir "${CALIBQD_CACHE_DIR}" \
        --output-dir "${CALIBQD_OUT_ABL}" \
        --skip-calibration > "${log_file}" 2>&1
    update_stage_status "abl:causal:all" "done" "${CALIBQD_OUT_ABL}"
    log_ts "[abl:causal:all] DONE"
fi

log_ts "=== All calibration and causal ablations completed cleanly ==="
