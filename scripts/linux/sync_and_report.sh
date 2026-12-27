#!/usr/bin/env bash
# Sync verified JSON outputs into manuscript tables/audit JSON and optionally compile main.pdf.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

STRICT=0
COMPILE_PDF=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --strict) STRICT=1; shift ;;
        --compile-pdf) COMPILE_PDF=1; shift ;;
        -h|--help)
            echo "Usage: $0 [--strict] [--compile-pdf]"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

activate_venv
log_file="${CALIBQD_LOG_DIR}/sync_report.log"
update_stage_status "sync" "running" "${CALIBQD_OUT_BENCH}"

STRICT_FLAG=()
if [[ "${STRICT}" -eq 1 ]]; then
    STRICT_FLAG=(--strict)
fi

log_ts "[sync] Running manuscript/scripts/sync_results.py ..."
python -u manuscript/scripts/sync_results.py \
    --multiseed-dir "${CALIBQD_OUT_BENCH}" \
    --causal-dir "${CALIBQD_OUT_ABL}" \
    ${STRICT_FLAG[@]+"${STRICT_FLAG[@]}"} 2>&1 | tee "${log_file}"

if [[ "${COMPILE_PDF}" -eq 1 ]]; then
    if command -v latexmk >/dev/null 2>&1; then
        log_ts "[sync] Compiling manuscript/main.pdf via latexmk ..."
        (cd manuscript && latexmk -pdf -interaction=nonstopmode main.tex) >> "${log_file}" 2>&1
    else
        log_ts "[WARN] latexmk not found; skipping PDF compilation."
    fi
fi

update_stage_status "sync" "done" "manuscript/generated/sync_audit_summary.json"
log_ts "[sync] DONE"
