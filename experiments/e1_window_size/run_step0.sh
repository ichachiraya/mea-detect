#!/usr/bin/env bash
# E1 step 0: the paper's main setting at batch size 1500 (the baseline row of the window study).
#
# Usage (Git Bash on Windows, or any bash on Linux/macOS):
#   bash experiments/e1_window_size/run_step0.sh [datasets] [seeds]
#     datasets  comma/space separated   (default: all 14 main pairs, MNLI last)
#     seeds     space separated         (default: "1 20 42")
# Other options (METHODS, MACHINE_NAME, PARALLEL_METHODS, DRY_RUN, ...) are env vars, see run_e1.sh.
# Compare the results with the paper afterwards: python experiments/e1_window_size/compare_step0.py
set -euo pipefail

E1_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -ge 1 ]]; then export DATASETS="$1"; fi
if [[ $# -ge 2 ]]; then export SEEDS="$2"; fi
export BATCH_SIZES=1500

exec bash "${E1_DIR}/run_e1.sh"
