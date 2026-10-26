#!/usr/bin/env bash
# E1 runner: the paper's main setting (MMD + Mahalanobis) for any datasets x batch sizes x seeds.
#
# Thin wrapper: runs the paper's driver
#   third_party/mmd-llm-mea-detection/new_main_experiment/run_new_main_experiment.sh
# UNCHANGED, once per (dataset, batch size), steered only through env vars that driver reads.
# Only BATCH_SIZE varies; everything else stays at the paper defaults. Each detector
# re-calibrates its threshold (95th percentile of benign-vs-benign scores) at the batch size
# it is given. One driver call per (dataset, batch size) = results saved as soon as it finishes.
#
# Settings (environment variables, default in brackets):
#   DATASETS          comma/space separated dataset names   [all 14 main pairs, MNLI last]
#   BATCH_SIZES       space separated                       [1500]
#   SEEDS             space separated                       [1 20 42]
#   METHODS           space separated                       [MMD Mahalanobis]
#   PARALLEL_METHODS  1 = run the methods at the same time  [0]
#   MACHINE_NAME      label saved with every run            [hostname]
#   RESULTS_DIR       relative to the repo root             [experiments/e1_window_size/results]
#   PYTHON_BIN        Python with torch + CUDA              [.venv python, else python3]
#   DEVICE            torch device                          [cuda]
#   DRY_RUN           1 = only print the plan               [0]
#
# Runs whose metadata.json already exists are skipped by the driver (FORCE=1 redoes them),
# so an interrupted run can simply be started again.
set -euo pipefail

E1_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${E1_DIR}/../.." && pwd)"
source "${E1_DIR}/lib.sh"

DRIVER="third_party/mmd-llm-mea-detection/new_main_experiment/run_new_main_experiment.sh"
# The driver cd's into third_party/mmd-llm-mea-detection/, so every path handed to it is
# relative to that folder: "../.." is the repo root. Relative paths also keep usernames and
# machine-specific folders out of the result files.
UP="../.."

ALL_DATASETS="Query_efficent_med model_leeching Meaeq_HATESPEECH Meaeq_AGNEWS Meaeq_SST-2 Meaeq_IMDB
ME_BERT_sst2_random ME_BERT_sst2_wiki ME_BERT_squad_random ME_BERT_squad_wiki
ME_BERT_boolq_random ME_BERT_boolq_wiki ME_BERT_mnli_random ME_BERT_mnli_wiki"
DATASETS="${DATASETS:-${ALL_DATASETS}}"
DATASETS="$(echo ${DATASETS//,/ })"   # commas -> spaces, collapse whitespace
BATCH_SIZES="${BATCH_SIZES:-1500}"
SEEDS="${SEEDS:-1 20 42}"
METHODS="${METHODS:-MMD Mahalanobis}"
PARALLEL_METHODS="${PARALLEL_METHODS:-0}"
MACHINE_NAME="$(e1_machine_name)"
RESULTS_DIR="${RESULTS_DIR:-experiments/e1_window_size/results}"
DEVICE="${DEVICE:-cuda}"
DRY_RUN="${DRY_RUN:-0}"

cd "${ROOT}"

# ---- checks before any work -------------------------------------------------------------
if [[ "${RESULTS_DIR}" == /* || "${RESULTS_DIR}" == ?:* ]]; then
  echo "RESULTS_DIR must be relative to the repo root, got: ${RESULTS_DIR}" >&2
  exit 1
fi
if [[ ! -f "${DRIVER}" ]]; then
  echo "Missing ${DRIVER}. Run: git submodule update --init --recursive" >&2
  exit 1
fi
for ds in ${DATASETS}; do
  if [[ ! -f "data/data/${ds}/normal/queries.jsonl" || ! -f "data/data/${ds}/attacker/queries.jsonl" ]]; then
    echo "Missing data for '${ds}' under data/data/. Run: bash scripts/download_data.sh" >&2
    exit 1
  fi
done

echo "E1 plan  machine=${MACHINE_NAME}  results=${RESULTS_DIR}"
echo "  datasets:    ${DATASETS}"
echo "  batch sizes: ${BATCH_SIZES}   seeds: ${SEEDS}   methods: ${METHODS}   parallel methods: ${PARALLEL_METHODS}"
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "DRY_RUN=1: nothing was run."
  exit 0
fi

e1_resolve_python "${ROOT}"
if [[ "${DEVICE}" == cuda* ]]; then
  "${PYTHON_BIN}" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 'torch.cuda.is_available() is False: install a CUDA build of PyTorch first')"
fi
e1_python3_shim

# ---- one driver call per (dataset, batch size) --------------------------------------------
failed=()
for ds in ${DATASETS}; do
  for bs in ${BATCH_SIZES}; do
    echo "=== ${ds}  bs=${bs}  seeds=[${SEEDS}]  $(date +%T)"
    start=$(date +%s)
    if env DATASETS="${ds}" SEEDS="${SEEDS}" METHODS="${METHODS}" BATCH_SIZE="${bs}" \
        DEVICE="${DEVICE}" MMD_DEVICE="${DEVICE}" COMPUTE_DEVICE="${DEVICE}" \
        PARALLEL_METHODS="${PARALLEL_METHODS}" \
        DATA_ROOT="${UP}/data/data" \
        CACHE_ROOT="${UP}/data/cache/e1" \
        RESULT_ROOT="${UP}/${RESULTS_DIR}" \
        OUTPUT_ROOT="${UP}/${RESULTS_DIR}/outputs" \
        LOG_ROOT="${UP}/${RESULTS_DIR}/logs" \
        ROW_ROOT="${UP}/${RESULTS_DIR}/rows/${ds}_bs${bs}" \
        SUMMARY_CSV="${UP}/${RESULTS_DIR}/runs_${ds}_bs${bs}.csv" \
        OVERALL_CSV="${UP}/${RESULTS_DIR}/overall_${ds}_bs${bs}.csv" \
        bash "${DRIVER}"; then
      status="ok"
    else
      status="FAILED"
      failed+=("${ds}/bs${bs}")
    fi
    # Stamp each finished run with the machine and software versions (only if not stamped yet).
    "${PYTHON_BIN}" experiments/e1_window_size/write_run_info.py \
      --results-dir "${RESULTS_DIR}" --dataset "${ds}" --batch-size "${bs}" \
      --seeds "${SEEDS}" --methods "${METHODS}" --machine "${MACHINE_NAME}" || true
    echo "=== ${ds}  bs=${bs}: ${status} in $(( $(date +%s) - start )) s"
  done
done

if (( ${#failed[@]} > 0 )); then
  echo "FAILED: ${failed[*]} (see ${RESULTS_DIR}/logs/)" >&2
  exit 1
fi
echo "E1 runs finished on ${MACHINE_NAME}."
