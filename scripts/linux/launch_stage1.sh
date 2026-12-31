#!/usr/bin/env bash
# Launch NeurIPS 2027 Stage-1 Dev Validation on Europa (CPU-only, seeds 0..2, walker2d/halfcheetah/ant).
# Runs Suite A (test-time behavioral/action constraints) + Suite B (physics/actuator faults) with
# IQL Tier-1, conformal LatentActor Tier-2, validation-checked diagonal-affine Tier-3, and all 8 baselines.
# Default sizing: 3 parallel tasks x 3 seed workers x 1 thread = 9 workers (zero thread oversubscription).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CALIBQD_CONFIG="${CALIBQD_CONFIG:-configs/neurips2027_stage1.json}"
export CALIBQD_OUT_BENCH="${CALIBQD_OUT_BENCH:-outputs/neurips2027_stage1}"
export CALIBQD_LOG_DIR="${CALIBQD_LOG_DIR:-logs/stage1}"
export CALIBQD_TASKS="${CALIBQD_TASKS:-walker2d halfcheetah ant}"
export CALIBQD_SEEDS="${CALIBQD_SEEDS:-0 1 2}"
export CALIBQD_EVAL_EPISODES="${CALIBQD_EVAL_EPISODES:-5}"
export CALIBQD_SUITE="${CALIBQD_SUITE:-dual}"
export CALIBQD_UNCERTAINTY_SOURCE="${CALIBQD_UNCERTAINTY_SOURCE:-auto}"
export CALIBQD_THREADS="${CALIBQD_THREADS:-1}"
export CALIBQD_SEED_WORKERS="${CALIBQD_SEED_WORKERS:-3}"
export CALIBQD_EXTENDED=0
export CALIBQD_STRICT_LOCKED=0

if [[ $# -eq 0 ]]; then
    exec bash "${SCRIPT_DIR}/launch_benchmark.sh" \
        --parallel \
        --threads "${CALIBQD_THREADS}" \
        --seed-workers "${CALIBQD_SEED_WORKERS}" \
        --no-extended
else
    exec bash "${SCRIPT_DIR}/launch_benchmark.sh" --no-extended "$@"
fi
