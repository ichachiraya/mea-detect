#!/usr/bin/env bash
# E1 window sweep: the paper's main setting at smaller batch sizes (default 1000 500 200 100 50).
#
# Usage (Git Bash on Windows, or any bash on Linux/macOS):
#   bash experiments/e1_window_size/run_sweep.sh [datasets] [batch_sizes] [seeds]
#     datasets     comma/space separated   (default: all 14 main pairs, MNLI last)
#     batch_sizes  space separated         (default: "1000 500 200 100 50")
#     seeds        space separated         (default: "1 20 42")
# The same settings can also be given as env vars (DATASETS, BATCH_SIZES, SEEDS); other
# options (METHODS, MACHINE_NAME, PARALLEL_METHODS, DRY_RUN, ...) are listed in run_e1.sh.
set -euo pipefail

E1_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -ge 1 ]]; then export DATASETS="$1"; fi
if [[ $# -ge 2 ]]; then export BATCH_SIZES="$2"; fi
if [[ $# -ge 3 ]]; then export SEEDS="$3"; fi
export BATCH_SIZES="${BATCH_SIZES:-1000 500 200 100 50}"

exec bash "${E1_DIR}/run_e1.sh"
