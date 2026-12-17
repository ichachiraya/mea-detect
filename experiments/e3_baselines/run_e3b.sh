#!/usr/bin/env bash
# E3b runner: every baseline under the E1 protocol.
#
# Calls experiments/e1_window_size/run_e1.sh UNCHANGED, once per method, steered only through
# the env vars it already reads (DATASETS, SEEDS, BATCH_SIZES, METHODS, RESULTS_DIR). One call
# per method lets us record the wall-clock time of each method separately.
#
# Settings (environment variables, default in brackets):
#   DATASETS     [all 14 main pairs]      SEEDS        [1 20 42]
#   BATCH_SIZES  [1500]                   METHODS      [MMD Mahalanobis PRADA SEAT PseudoEnergy CAP DATE]
#   STAGE        label written to the timing file, e.g. smoke / repro1500 / sweep   [run]
#
# Timing: one line per (stage, method) is appended to results/timing.csv. Runs that already have
# metadata.json are skipped by the paper's driver, so a re-run only times the missing work.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
cd "${ROOT}"

export RESULTS_DIR="experiments/e3_baselines/results"
METHODS_LIST="${METHODS:-MMD Mahalanobis PRADA SEAT PseudoEnergy CAP DATE}"
STAGE="${STAGE:-run}"
TIMING="${RESULTS_DIR}/timing.csv"
mkdir -p "${RESULTS_DIR}"
[[ -f "${TIMING}" ]] || echo "stage,method,datasets,batch_sizes,seeds,status,seconds,started,finished" > "${TIMING}"

failed=()
for m in ${METHODS_LIST}; do
  started="$(date -Iseconds)"
  t0=$(date +%s)
  if METHODS="${m}" bash experiments/e1_window_size/run_e1.sh; then status=ok; else status=FAILED; failed+=("${m}"); fi
  secs=$(( $(date +%s) - t0 ))
  echo "${STAGE},${m},\"${DATASETS:-all}\",\"${BATCH_SIZES:-1500}\",\"${SEEDS:-1 20 42}\",${status},${secs},${started},$(date -Iseconds)" >> "${TIMING}"
  echo "### ${STAGE} ${m}: ${status} in ${secs} s"
done

if (( ${#failed[@]} > 0 )); then
  echo "FAILED methods: ${failed[*]}" >&2
  exit 1
fi
