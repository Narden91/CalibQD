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
SEED_WORKERS="${CALIBQD_SEED_WORKERS:-1}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --parallel) MODE="parallel"; shift ;;
        --sequential) MODE="sequential"; shift ;;
        --tasks) CALIBQD_TASKS="$2"; shift 2 ;;
        --cal-seeds) CAL_SEEDS="$2"; shift 2 ;;
        --causal-seeds) CAUSAL_SEEDS="$2"; shift 2 ;;
        --eval-episodes) CAUSAL_EPISODES="$2"; shift 2 ;;
        --suite) CALIBQD_SUITE="$2"; shift 2 ;;
        --uncertainty-source) CALIBQD_UNCERTAINTY_SOURCE="$2"; shift 2 ;;
        --threads) CALIBQD_THREADS="$2"; shift 2 ;;
        --seed-workers) SEED_WORKERS="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--parallel|--sequential] [--tasks '...'] [--cal-seeds '16..25'] [--causal-seeds '16..20'] [--eval-episodes 5] [--suite full|dual] [--uncertainty-source auto] [--threads auto|4] [--seed-workers auto|1]"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

# shellcheck disable=SC2206
TASKS=(${CALIBQD_TASKS})
# shellcheck disable=SC2206
CAL_S=(${CAL_SEEDS})
# shellcheck disable=SC2206
CAU_S=(${CAUSAL_SEEDS})

export CALIBQD_SEED_WORKERS="${SEED_WORKERS}"
if [[ "${CALIBQD_THREADS}" == "auto" || "${CALIBQD_SEED_WORKERS}" == "auto" ]]; then
    auto_size_multithread "${#TASKS[@]}" "${#CAU_S[@]}" "${MODE}"
    SEED_WORKERS="${CALIBQD_SEED_WORKERS}"
fi

if ! [[ "${SEED_WORKERS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] --seed-workers must be a positive integer or 'auto'; got '${SEED_WORKERS}'." >&2
    exit 2
fi

activate_venv
configure_threads "${CALIBQD_THREADS}"
verify_locked_config

TASK_WORKERS=1
if [[ "${MODE}" == "parallel" ]]; then
    TASK_WORKERS="${#TASKS[@]}"
fi
warn_if_oversubscribed "$(( TASK_WORKERS * SEED_WORKERS ))" "${CALIBQD_THREADS}"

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

merge_seed_causal_task() {
    local task="$1"
    local sub_out="$2"
    SUB_OUT="${sub_out}" TASK_NAME="${task}" SEEDS_STR="${CAUSAL_SEEDS}" python -c "
import importlib.util
import json
import os
from pathlib import Path

spec = importlib.util.spec_from_file_location('run_causal_ablations', 'scripts/run_causal_ablations.py')
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)

sub_out = Path(os.environ['SUB_OUT'])
task = os.environ['TASK_NAME']
seeds = [int(x) for x in os.environ['SEEDS_STR'].split()]
specs = [
    ('detector_3way.json', ['bc', 'calibqd_combined', 'calibqd_rmse_only', 'calibqd_conformal_dyn', 'calibqd_conformal_only'], 'calibqd_conformal_dyn'),
    ('mpr_distillation.json', ['bc', 'calibqd_distilled', 'calibqd_combined', 'mpr_matched'], 'mpr_matched'),
    ('online_adapter_cmp.json', ['bc', 'calibqd_diagonal', 'calibqd_diagonal_no_oos_check', 'calibqd_coupled_ridge', 'calibqd_online_sgd'], 'calibqd_diagonal'),
    ('eta_with_refs.json', ['bc', 'direct_takeover', 'eta_0.00', 'eta_0.25', 'eta_0.50', 'eta_1.00'], 'eta_0.00'),
    ('td3bc_plugin.json', ['bc', 'calibqd_bc', 'td3bc', 'calibqd_td3bc', 'dt_td3bc'], 'td3bc'),
    ('qd_calibration_ablation.json', ['qd_unpenalized_raw', 'qd_split_conformal', 'qd_pac_mondrian'], 'qd_unpenalized_raw'),
]
for fn, methods, ref in specs:
    template = None
    seed_map = {}
    for s in seeds:
        p = sub_out / 'by_seed' / f'seed_{s}' / fn
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding='utf-8'))
        if template is None:
            template = dict(data)
            template['seeds'] = list(seeds)
            template['tasks'] = {}
        t_data = data.get('tasks', {}).get(task, {})
        seed_map.update(t_data.get('per_seed', {}))
    if template is None or not seed_map:
        continue
    agg_m = {}
    for m in methods:
        nom_v = [seed_map[str(s)][m]['nominal_return'] for s in seeds if str(s) in seed_map and seed_map[str(s)][m]['nominal_return'] is not None]
        pers_v = [seed_map[str(s)][m]['persistent_return'] for s in seeds if str(s) in seed_map and seed_map[str(s)][m]['persistent_return'] is not None]
        sud_v = [seed_map[str(s)][m]['sudden_post_fault_return'] for s in seeds if str(s) in seed_map and seed_map[str(s)][m]['sudden_post_fault_return'] is not None]
        ms_v = [seed_map[str(s)][m]['shifted_step_ms'] for s in seeds if str(s) in seed_map and seed_map[str(s)][m]['shifted_step_ms'] is not None]
        s2_v = [seed_map[str(s)][m]['shifted_s2_rate'] for s in seeds if str(s) in seed_map and seed_map[str(s)][m]['shifted_s2_rate'] is not None]
        al_v = [seed_map[str(s)][m]['nominal_alarm_rate'] for s in seeds if str(s) in seed_map and seed_map[str(s)][m]['nominal_alarm_rate'] is not None]
        sa_viol = [seed_map[str(s)][m].get('suite_a_violation_rate') for s in seeds if str(s) in seed_map and seed_map[str(s)][m].get('suite_a_violation_rate') is not None]
        sa_fwr = [seed_map[str(s)][m].get('suite_a_fwr') for s in seeds if str(s) in seed_map and seed_map[str(s)][m].get('suite_a_fwr') is not None]
        sa_cret = [seed_map[str(s)][m].get('suite_a_constrained_return') for s in seeds if str(s) in seed_map and seed_map[str(s)][m].get('suite_a_constrained_return') is not None]
        entry = {
            'nominal_return': mod._mean_sd(nom_v),
            'nominal_alarm_rate': mod._mean_sd(al_v),
            'persistent_return': mod._mean_sd(pers_v),
            'sudden_post_fault_return': mod._mean_sd(sud_v),
            'shifted_step_ms': mod._mean_sd(ms_v),
            'shifted_s2_rate': mod._mean_sd(s2_v),
        }
        if sa_viol:
            entry['suite_a_violation_rate'] = mod._mean_sd(sa_viol)
        if sa_fwr:
            entry['suite_a_fwr'] = mod._mean_sd(sa_fwr)
        if sa_cret:
            entry['suite_a_constrained_return'] = mod._mean_sd(sa_cret)
        if m != ref and len(pers_v) == len(seeds):
            ref_v = [seed_map[str(s)][ref]['persistent_return'] for s in seeds]
            deltas = [a - b for a, b in zip(pers_v, ref_v, strict=True)]
            entry['delta_vs_ref'] = {
                **mod._mean_sd(deltas),
                'p_perm': mod.paired_permutation_pvalue(pers_v, ref_v, seed=42),
            }
        agg_m[m] = entry
    p_keys = [m for m in methods if 'delta_vs_ref' in agg_m[m]]
    raw_ps = [float(agg_m[m]['delta_vs_ref']['p_perm']) for m in p_keys]
    for m_k, p_h, q_b in zip(p_keys, mod._holm_bonferroni(raw_ps), mod._benjamini_hochberg(raw_ps), strict=True):
        agg_m[m_k]['delta_vs_ref']['p_holm'] = p_h
        agg_m[m_k]['delta_vs_ref']['q_bh'] = q_b
    template['tasks'][task] = {'per_seed': seed_map, 'summary': agg_m}
    (sub_out / fn).write_text(json.dumps(template, indent=2) + '\n', encoding='utf-8')
"
}

run_causal_task() {
    local task="$1"
    local sub_out="${CALIBQD_OUT_ABL}/by_task/${task}"
    local log_file="${CALIBQD_LOG_DIR}/ablation_causal_${task}.log"
    mkdir -p "${sub_out}"
    update_stage_status "abl:causal:${task}" "running" "seeds=${CAUSAL_SEEDS} seed_workers=${SEED_WORKERS}"
    log_ts "[abl:causal:${task}] starting (seeds=${CAUSAL_SEEDS}, eps=${CAUSAL_EPISODES}, src=${CALIBQD_UNCERTAINTY_SOURCE}, seed_workers=${SEED_WORKERS})"

    if (( SEED_WORKERS > 1 && ${#CAU_S[@]} > 1 )); then
        local active_pids=()
        local failed=0
        local s
        for s in "${CAU_S[@]}"; do
            local seed_out="${sub_out}/by_seed/seed_${s}"
            local seed_log="${CALIBQD_LOG_DIR}/ablation_causal_${task}_s${s}.log"
            mkdir -p "${seed_out}"
            python -u scripts/run_causal_ablations.py \
                --config "${CALIBQD_CONFIG}" \
                --tasks "${task}" \
                --seeds "${s}" \
                --eval-episodes "${CAUSAL_EPISODES}" \
                --perturbation-suite "${CALIBQD_SUITE}" \
                --uncertainty-source "${CALIBQD_UNCERTAINTY_SOURCE}" \
                --checkpoint-root "${CALIBQD_OUT_BENCH}" \
                --dataset-cache-dir "${CALIBQD_CACHE_DIR}" \
                --output-dir "${seed_out}" \
                --skip-calibration > "${seed_log}" 2>&1 &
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
            update_stage_status "abl:causal:${task}" "failed" "see ${CALIBQD_LOG_DIR}/ablation_causal_${task}_s*.log"
            log_ts "[abl:causal:${task}] FAILED in seed worker pool"
            return 1
        fi
        merge_seed_causal_task "${task}" "${sub_out}" > "${log_file}" 2>&1
        update_stage_status "abl:causal:${task}" "done" "${sub_out}"
        log_ts "[abl:causal:${task}] DONE"
        return 0
    fi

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
elif (( SEED_WORKERS > 1 )); then
    for t in "${TASKS[@]}"; do
        run_causal_task "${t}"
    done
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
