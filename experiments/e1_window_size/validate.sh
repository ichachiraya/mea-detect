#!/usr/bin/env bash
# Mandatory first run on a new machine: model_leeching, seed 42, batch 1500, MMD + Mahalanobis.
#
# Results go to experiments/e1_window_size/results/validation/<machine>/, apart from the real
# results. The check passes only if this machine reproduces exactly the numbers the paper's
# authors stored (and our reference machine reproduced):
#   MMD          FPR 0.0  TPR 5/10/25/50/100 = 100/100/100/100/100
#   Mahalanobis  FPR 6.0  TPR 5/10/25/50/100 =  30/ 80/100/100/100
#
# Usage: [MACHINE_NAME=<name>] bash experiments/e1_window_size/validate.sh
set -euo pipefail

E1_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${E1_DIR}/../.." && pwd)"
source "${E1_DIR}/lib.sh"

MACHINE_NAME="$(e1_machine_name)"
VALIDATION_DIR="experiments/e1_window_size/results/validation/${MACHINE_NAME}"

MACHINE_NAME="${MACHINE_NAME}" RESULTS_DIR="${VALIDATION_DIR}" \
  DATASETS="model_leeching" BATCH_SIZES="1500" SEEDS="42" METHODS="MMD Mahalanobis" \
  bash "${E1_DIR}/run_e1.sh"

cd "${ROOT}"
e1_resolve_python "${ROOT}"
"${PYTHON_BIN}" experiments/e1_window_size/check_validation.py "${VALIDATION_DIR}"
