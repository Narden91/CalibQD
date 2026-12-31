#!/usr/bin/env bash
# Launch NeurIPS 2027 Stage-1 Dev Validation on Europa (CPU-only, seeds 0..2, walker2d/halfcheetah/ant).
# Runs Suite A (test-time behavioral/action constraints) + Suite B (physics/actuator faults) with
# IQL Tier-1, conformal LatentActor Tier-2, OOS-MSE diagonal-affine Tier-3, and all 8 baselines.
# Auto-sizes multithreading from nproc after CLI parsing; supports --tmux, --all-5-tasks,
# --with-ablations, --with-latency, and --smoke.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

_USER_CONFIG="${CALIBQD_CONFIG:-}"
_USER_OUT_BENCH="${CALIBQD_OUT_BENCH:-}"
_USER_OUT_ABL="${CALIBQD_OUT_ABL:-}"
_USER_LOG_DIR="${CALIBQD_LOG_DIR:-}"
_USER_TASKS="${CALIBQD_TASKS:-}"
_USER_SEEDS="${CALIBQD_SEEDS:-}"
_USER_EVAL_EPISODES="${CALIBQD_EVAL_EPISODES:-}"
_USER_SUITE="${CALIBQD_SUITE:-}"
_USER_THREADS="${CALIBQD_THREADS:-}"
_USER_SEED_WORKERS="${CALIBQD_SEED_WORKERS:-}"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"
apply_stage1_defaults

if [[ -n "${_USER_CONFIG}" ]]; then export CALIBQD_CONFIG="${_USER_CONFIG}"; fi
if [[ -n "${_USER_OUT_BENCH}" ]]; then export CALIBQD_OUT_BENCH="${_USER_OUT_BENCH}"; fi
if [[ -n "${_USER_OUT_ABL}" ]]; then export CALIBQD_OUT_ABL="${_USER_OUT_ABL}"; fi
if [[ -n "${_USER_LOG_DIR}" ]]; then export CALIBQD_LOG_DIR="${_USER_LOG_DIR}"; fi
if [[ -n "${_USER_TASKS}" ]]; then export CALIBQD_TASKS="${_USER_TASKS}"; fi
if [[ -n "${_USER_SEEDS}" ]]; then export CALIBQD_SEEDS="${_USER_SEEDS}"; fi
if [[ -n "${_USER_EVAL_EPISODES}" ]]; then export CALIBQD_EVAL_EPISODES="${_USER_EVAL_EPISODES}"; fi
if [[ -n "${_USER_SUITE}" ]]; then export CALIBQD_SUITE="${_USER_SUITE}"; fi
export CALIBQD_THREADS="${_USER_THREADS:-auto}"
export CALIBQD_SEED_WORKERS="${_USER_SEED_WORKERS:-auto}"

MODE="parallel"
USE_TMUX=0
SMOKE=0
ALL_FIVE=0
WITH_ABLATIONS=0
WITH_LATENCY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tmux) USE_TMUX=1; shift ;;
        --smoke) SMOKE=1; shift ;;
        --all-5-tasks) ALL_FIVE=1; shift ;;
        --with-ablations) WITH_ABLATIONS=1; shift ;;
        --with-latency) WITH_LATENCY=1; shift ;;
        --parallel) MODE="parallel"; shift ;;
        --sequential) MODE="sequential"; shift ;;
        --config) export CALIBQD_CONFIG="$2"; shift 2 ;;
        --tasks) export CALIBQD_TASKS="$2"; shift 2 ;;
        --seeds) export CALIBQD_SEEDS="$2"; export CALIBQD_CAUSAL_SEEDS="$2"; export CALIBQD_CAL_SEEDS="$2"; shift 2 ;;
        --eval-episodes) export CALIBQD_EVAL_EPISODES="$2"; shift 2 ;;
        --suite) export CALIBQD_SUITE="$2"; shift 2 ;;
        --uncertainty-source) export CALIBQD_UNCERTAINTY_SOURCE="$2"; shift 2 ;;
        --threads) export CALIBQD_THREADS="$2"; shift 2 ;;
        --seed-workers) export CALIBQD_SEED_WORKERS="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--tmux] [--smoke] [--all-5-tasks] [--with-ablations] [--with-latency] [--parallel|--sequential] [--tasks '...'] [--seeds '0 1 2'] [--eval-episodes 5] [--suite dual] [--threads auto|N] [--seed-workers auto|N]"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ "${ALL_FIVE}" -eq 1 ]]; then
    export CALIBQD_TASKS="walker2d hopper halfcheetah pen ant"
fi
mkdir -p "${CALIBQD_OUT_BENCH}" "${CALIBQD_OUT_ABL}" "${CALIBQD_CACHE_DIR}" "${CALIBQD_LOG_DIR}"

if [[ "${SMOKE}" -eq 1 ]]; then
    exec bash "${SCRIPT_DIR}/launch_benchmark.sh" --smoke --no-extended --threads "${CALIBQD_THREADS}"
fi

# shellcheck disable=SC2206
_TASKS_ARR=(${CALIBQD_TASKS})
# shellcheck disable=SC2206
_SEEDS_ARR=(${CALIBQD_SEEDS})
if [[ "${CALIBQD_THREADS}" == "auto" || "${CALIBQD_SEED_WORKERS}" == "auto" ]]; then
    auto_size_multithread "${#_TASKS_ARR[@]}" "${#_SEEDS_ARR[@]}" "${MODE}"
fi

if [[ "${USE_TMUX}" -eq 1 ]]; then
    FWD=(--"${MODE}" --threads "${CALIBQD_THREADS}" --seed-workers "${CALIBQD_SEED_WORKERS}")
    if [[ "${WITH_ABLATIONS}" -eq 1 ]]; then FWD+=(--with-ablations); fi
    if [[ "${WITH_LATENCY}" -eq 1 ]]; then FWD+=(--with-latency); fi
    launch_in_tmux "${CALIBQD_TMUX_SESSION}" bash scripts/linux/launch_stage1.sh "${FWD[@]}"
    echo "  Monitor : bash scripts/linux/launch_status.sh --stage1"
    exit 0
fi

bash "${SCRIPT_DIR}/launch_benchmark.sh" \
    "--${MODE}" \
    --threads "${CALIBQD_THREADS}" \
    --seed-workers "${CALIBQD_SEED_WORKERS}" \
    --no-extended

if [[ "${WITH_ABLATIONS}" -eq 1 ]]; then
    bash "${SCRIPT_DIR}/launch_ablations.sh" \
        "--${MODE}" \
        --threads "${CALIBQD_THREADS}" \
        --seed-workers "${CALIBQD_SEED_WORKERS}" \
        --cal-seeds "${CALIBQD_SEEDS}" \
        --causal-seeds "${CALIBQD_SEEDS}" \
        --eval-episodes "${CALIBQD_EVAL_EPISODES}" \
        --suite "${CALIBQD_SUITE}"
fi

if [[ "${WITH_LATENCY}" -eq 1 ]]; then
    bash "${SCRIPT_DIR}/launch_latency.sh" \
        --task "${_TASKS_ARR[0]}" \
        --seed "${_SEEDS_ARR[0]}" \
        --threads "${CALIBQD_THREADS}" \
        --skip-gpu
fi

update_stage_status "stage1" "done" "${CALIBQD_OUT_BENCH}"
log_ts "=== NeurIPS 2027 Stage-1 completed cleanly ==="
