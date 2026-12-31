#!/usr/bin/env bash
# Launch NeurIPS 2027 Stage-2 Locked Held-Out Confirmation on Europa:
#   - All 5 tasks (walker2d, hopper, halfcheetah, pen, ant)
#   - Fresh untouched seeds 26..35 (10 episodes/condition, Suite A + Suite B dual evaluation)
#   - Leak-free calibration (seeds 26..35) + causal ablations & Check 4 (seeds 26..30)
#   - Warmed CPU 1t/4t latency profiling (including Suite A constrained control)
# Refuses to run unless configs/neurips2027_stage2_locked.json exists (or --config / --allow-unlocked).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

_USER_CONFIG="${CALIBQD_CONFIG:-}"
_USER_OUT_BENCH="${CALIBQD_OUT_BENCH:-}"
_USER_OUT_ABL="${CALIBQD_OUT_ABL:-}"
_USER_LOG_DIR="${CALIBQD_LOG_DIR:-}"
_USER_TASKS="${CALIBQD_TASKS:-}"
_USER_SEEDS="${CALIBQD_SEEDS:-}"
_USER_CAUSAL_SEEDS="${CALIBQD_CAUSAL_SEEDS:-}"
_USER_EVAL_EPISODES="${CALIBQD_EVAL_EPISODES:-}"
_USER_THREADS="${CALIBQD_THREADS:-}"
_USER_SEED_WORKERS="${CALIBQD_SEED_WORKERS:-}"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"
apply_stage2_defaults

if [[ -n "${_USER_CONFIG}" ]]; then export CALIBQD_CONFIG="${_USER_CONFIG}"; fi
if [[ -n "${_USER_OUT_BENCH}" ]]; then export CALIBQD_OUT_BENCH="${_USER_OUT_BENCH}"; fi
if [[ -n "${_USER_OUT_ABL}" ]]; then export CALIBQD_OUT_ABL="${_USER_OUT_ABL}"; fi
if [[ -n "${_USER_LOG_DIR}" ]]; then export CALIBQD_LOG_DIR="${_USER_LOG_DIR}"; fi
if [[ -n "${_USER_TASKS}" ]]; then export CALIBQD_TASKS="${_USER_TASKS}"; fi
if [[ -n "${_USER_SEEDS}" ]]; then export CALIBQD_SEEDS="${_USER_SEEDS}"; fi
if [[ -n "${_USER_CAUSAL_SEEDS}" ]]; then export CALIBQD_CAUSAL_SEEDS="${_USER_CAUSAL_SEEDS}"; fi
if [[ -n "${_USER_EVAL_EPISODES}" ]]; then export CALIBQD_EVAL_EPISODES="${_USER_EVAL_EPISODES}"; fi
export CALIBQD_THREADS="${_USER_THREADS:-auto}"
export CALIBQD_SEED_WORKERS="${_USER_SEED_WORKERS:-auto}"

MODE="parallel"
USE_TMUX=0
ALLOW_UNLOCKED=0
SKIP_ABLATIONS=0
SKIP_LATENCY=0
WITH_SYNC=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tmux) USE_TMUX=1; shift ;;
        --allow-unlocked) ALLOW_UNLOCKED=1; shift ;;
        --skip-ablations) SKIP_ABLATIONS=1; shift ;;
        --skip-latency) SKIP_LATENCY=1; shift ;;
        --with-sync) WITH_SYNC=1; shift ;;
        --parallel) MODE="parallel"; shift ;;
        --sequential) MODE="sequential"; shift ;;
        --config) export CALIBQD_CONFIG="$2"; shift 2 ;;
        --tasks) export CALIBQD_TASKS="$2"; shift 2 ;;
        --seeds) export CALIBQD_SEEDS="$2"; export CALIBQD_CAL_SEEDS="$2"; shift 2 ;;
        --causal-seeds) export CALIBQD_CAUSAL_SEEDS="$2"; shift 2 ;;
        --eval-episodes) export CALIBQD_EVAL_EPISODES="$2"; shift 2 ;;
        --uncertainty-source) export CALIBQD_UNCERTAINTY_SOURCE="$2"; shift 2 ;;
        --threads) export CALIBQD_THREADS="$2"; shift 2 ;;
        --seed-workers) export CALIBQD_SEED_WORKERS="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--tmux] [--config configs/neurips2027_stage2_locked.json] [--allow-unlocked] [--parallel|--sequential] [--skip-ablations] [--skip-latency] [--with-sync] [--tasks '...'] [--seeds '26 ... 35'] [--causal-seeds '26 27 28 29 30'] [--eval-episodes 10] [--threads auto|N] [--seed-workers auto|N]"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ ! -f "${CALIBQD_CONFIG}" ]]; then
    echo "[ERROR] Stage-2 config not found: ${CALIBQD_CONFIG}" >&2
    exit 1
fi
if [[ "${ALLOW_UNLOCKED}" -eq 0 && "${CALIBQD_CONFIG}" != *locked* ]]; then
    echo "[ERROR] Stage 2 requires a locked config (e.g. configs/neurips2027_stage2_locked.json)." >&2
    echo "        Complete Stage-1 checks 1-4, copy the final config to configs/neurips2027_stage2_locked.json," >&2
    echo "        record its SHA-256, or pass --allow-unlocked to override." >&2
    exit 2
fi

mkdir -p "${CALIBQD_OUT_BENCH}" "${CALIBQD_OUT_ABL}" "${CALIBQD_CACHE_DIR}" "${CALIBQD_LOG_DIR}"

# shellcheck disable=SC2206
_TASKS_ARR=(${CALIBQD_TASKS})
# shellcheck disable=SC2206
_SEEDS_ARR=(${CALIBQD_SEEDS})
if [[ "${CALIBQD_THREADS}" == "auto" || "${CALIBQD_SEED_WORKERS}" == "auto" ]]; then
    auto_size_multithread "${#_TASKS_ARR[@]}" "${#_SEEDS_ARR[@]}" "${MODE}"
fi

if [[ "${USE_TMUX}" -eq 1 ]]; then
    FWD=(--"${MODE}" --config "${CALIBQD_CONFIG}" --threads "${CALIBQD_THREADS}" --seed-workers "${CALIBQD_SEED_WORKERS}")
    if [[ "${ALLOW_UNLOCKED}" -eq 1 ]]; then FWD+=(--allow-unlocked); fi
    if [[ "${SKIP_ABLATIONS}" -eq 1 ]]; then FWD+=(--skip-ablations); fi
    if [[ "${SKIP_LATENCY}" -eq 1 ]]; then FWD+=(--skip-latency); fi
    if [[ "${WITH_SYNC}" -eq 1 ]]; then FWD+=(--with-sync); fi
    launch_in_tmux "${CALIBQD_TMUX_SESSION}" bash scripts/linux/launch_stage2.sh "${FWD[@]}"
    echo "  Monitor : bash scripts/linux/launch_status.sh --stage2"
    exit 0
fi

bash "${SCRIPT_DIR}/launch_benchmark.sh" \
    "--${MODE}" \
    --threads "${CALIBQD_THREADS}" \
    --seed-workers "${CALIBQD_SEED_WORKERS}" \
    --no-extended

if [[ "${SKIP_ABLATIONS}" -eq 0 ]]; then
    bash "${SCRIPT_DIR}/launch_ablations.sh" \
        "--${MODE}" \
        --threads "${CALIBQD_THREADS}" \
        --seed-workers "${CALIBQD_SEED_WORKERS}" \
        --cal-seeds "${CALIBQD_CAL_SEEDS}" \
        --causal-seeds "${CALIBQD_CAUSAL_SEEDS}" \
        --eval-episodes "${CALIBQD_CAUSAL_EPISODES}" \
        --suite "${CALIBQD_SUITE}"
fi

if [[ "${SKIP_LATENCY}" -eq 0 ]]; then
    bash "${SCRIPT_DIR}/launch_latency.sh" \
        --task "${_TASKS_ARR[0]}" \
        --seed "${_SEEDS_ARR[0]}" \
        --threads "${CALIBQD_THREADS}" \
        --skip-gpu
fi

if [[ "${WITH_SYNC}" -eq 1 ]]; then
    bash "${SCRIPT_DIR}/sync_and_report.sh"
fi

update_stage_status "stage2" "done" "${CALIBQD_OUT_BENCH}"
log_ts "=== NeurIPS 2027 Stage-2 held-out confirmation completed cleanly ==="
