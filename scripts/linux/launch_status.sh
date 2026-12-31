#!/usr/bin/env bash
# Live status monitor for CalibQD Linux server runs (tmux, PIDs, completed seeds, ablations, log tails).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage1) apply_stage1_defaults; shift ;;
        --stage2) apply_stage2_defaults; shift ;;
        --all-5-tasks) export CALIBQD_TASKS="walker2d hopper halfcheetah pen ant"; shift ;;
        --tasks) export CALIBQD_TASKS="$2"; shift 2 ;;
        --seeds) export CALIBQD_SEEDS="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--stage1|--stage2] [--all-5-tasks] [--tasks '...'] [--seeds '...']"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

echo "=================================================================="
echo " CalibQD Run Status — $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo " Config : ${CALIBQD_CONFIG}"
echo " Bench  : ${CALIBQD_OUT_BENCH}"
echo " Abl    : ${CALIBQD_OUT_ABL}"
echo "=================================================================="

echo ""
echo "[1] tmux session (${CALIBQD_TMUX_SESSION}):"
if command -v tmux >/dev/null 2>&1; then
    if tmux has-session -t "${CALIBQD_TMUX_SESSION}" 2>/dev/null; then
        echo "  RUNNING (attach with: tmux attach -t ${CALIBQD_TMUX_SESSION})"
    else
        echo "  not active"
    fi
else
    echo "  tmux not installed"
fi

echo ""
echo "[2] Active CalibQD Python processes:"
pgrep -af "scripts/(run_benchmark|run_causal_ablations|profile_latency)\.py" || echo "  (none running)"

echo ""
echo "[3] Completed benchmark seeds per task:"
# shellcheck disable=SC2206
TASKS=(${CALIBQD_TASKS})
# shellcheck disable=SC2206
SEEDS=(${CALIBQD_SEEDS})
TOTAL_EXPECTED=$(( ${#TASKS[@]} * ${#SEEDS[@]} ))
TOTAL_DONE=0
for t in "${TASKS[@]}"; do
    done_cnt=0
    for s in "${SEEDS[@]}"; do
        if [[ -f "${CALIBQD_OUT_BENCH}/${t}/seed_${s}.json" ]]; then
            done_cnt=$((done_cnt + 1))
        fi
    done
    TOTAL_DONE=$((TOTAL_DONE + done_cnt))
    res_mark="pending"
    if [[ -f "${CALIBQD_OUT_BENCH}/${t}/results.json" ]]; then
        res_mark="results.json OK"
    fi
    printf "  %-12s : %2d / %2d seeds  (%s)\n" "${t}" "${done_cnt}" "${#SEEDS[@]}" "${res_mark}"
done
printf "  %-12s : %2d / %2d seeds\n" "TOTAL" "${TOTAL_DONE}" "${TOTAL_EXPECTED}"

echo ""
echo "[4] Ablation & latency JSON artifacts:"
for fn in calibration_4tasks_leakfree.json detector_3way.json mpr_distillation.json online_adapter_cmp.json eta_with_refs.json td3bc_plugin.json qd_calibration_ablation.json latency_profile.json; do
    if [[ -f "${CALIBQD_OUT_ABL}/${fn}" ]]; then
        sz="$(du -h "${CALIBQD_OUT_ABL}/${fn}" | awk '{print $1}')"
        printf "  [DONE]    %-34s (%s)\n" "${fn}" "${sz}"
    else
        printf "  [PENDING] %-34s\n" "${fn}"
    fi
done

echo ""
echo "[5] Recent stage status transitions:"
if [[ -f "${CALIBQD_LOG_DIR}/stage_status.tsv" ]]; then
    tail -n 12 "${CALIBQD_LOG_DIR}/stage_status.tsv"
else
    echo "  (no stage_status.tsv yet)"
fi

echo ""
echo "[6] Latest log lines:"
for f in "${CALIBQD_LOG_DIR}"/*.log; do
    if [[ -f "${f}" ]]; then
        last_line="$(tail -n 1 "${f}" 2>/dev/null || true)"
        printf "  %-28s | %s\n" "$(basename "${f}")" "${last_line:0:90}"
    fi
done
