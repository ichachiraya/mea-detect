#!/usr/bin/env bash
# E1 step 0: reproduce the paper's main setting (MMD + Mahalanobis, batch 1500) for ONE dataset.
#
# This is only a thin wrapper. It runs the paper's own driver
# third_party/mmd-llm-mea-detection/new_main_experiment/run_new_main_experiment.sh UNCHANGED
# and controls it purely through the environment variables that driver already reads:
#   - DATA_ROOT points at our nested download (data/data/<dataset>/) instead of the
#     submodule's data/ folder, so nothing is written into third_party/.
#   - OUTPUT_ROOT / LOG_ROOT / RESULT_ROOT send all outputs to experiments/e1_window_size/results/.
#   - CACHE_ROOT keeps embedding caches (.npy, large) in data/cache/, which is gitignored.
#   - SUMMARY_CSV / ROW_ROOT are per dataset, because the driver overwrites its summary CSV
#     and deletes ROW_ROOT/*.csv on every call. One call per dataset = results saved
#     as soon as that dataset finishes.
#
# Usage (Git Bash, from anywhere):
#   bash experiments/e1_window_size/run_step0.sh <dataset> [seeds]
#   e.g. bash experiments/e1_window_size/run_step0.sh model_leeching "42"
set -euo pipefail

DATASET="${1:?usage: run_step0.sh <dataset> [seeds]}"
SEEDS="${2:-1 20 42}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Git Bash: use C:/... style paths, because the Python scripts are native Windows programs.
if command -v cygpath >/dev/null 2>&1; then
  ROOT="$(cygpath -m "${ROOT}")"
fi
RESULTS="${ROOT}/experiments/e1_window_size/results"

# The driver calls `python3`. On Windows that name is usually the Microsoft Store stub,
# so point it at the project venv through a tiny shim placed first on PATH.
PYTHON_BIN="${PYTHON_BIN:-${ROOT}/.venv/Scripts/python.exe}"
if [[ -x "${PYTHON_BIN}" ]]; then
  SHIM_DIR="$(mktemp -d)"
  printf '#!/usr/bin/env bash\nexec "%s" "$@"\n' "${PYTHON_BIN}" > "${SHIM_DIR}/python3"
  chmod +x "${SHIM_DIR}/python3"
  export PATH="${SHIM_DIR}:${PATH}"
fi

export DATASETS="${DATASET}"
export SEEDS
export METHODS="MMD Mahalanobis"
export BATCH_SIZE=1500
export DEVICE=cuda MMD_DEVICE=cuda COMPUTE_DEVICE=cuda
export PARALLEL_METHODS=0           # run methods one after another (clean timing, less GPU memory)
export DATA_ROOT="${ROOT}/data/data"
export OUTPUT_ROOT="${RESULTS}/outputs"
export LOG_ROOT="${RESULTS}/logs"
export RESULT_ROOT="${RESULTS}"
export ROW_ROOT="${RESULTS}/rows/${DATASET}"
export CACHE_ROOT="${ROOT}/data/cache/e1"
export SUMMARY_CSV="${RESULTS}/runs_${DATASET}_bs${BATCH_SIZE}.csv"
export OVERALL_CSV="${RESULTS}/overall_${DATASET}_bs${BATCH_SIZE}.csv"

start=$(date +%s)
bash "${ROOT}/third_party/mmd-llm-mea-detection/new_main_experiment/run_new_main_experiment.sh"
echo "E1 step 0: ${DATASET} seeds=[${SEEDS}] finished in $(( $(date +%s) - start )) s"
